"""SQLite checkpoint for the resumable crawl.

Tables:

* ``stages``   one-shot steps that are finished (rated_list, contest_list, problemset).
* ``items``    per-item state for ``user_status`` (key = handle) and ``rating_changes``
               (key = contest id): ``ok`` | ``skipped`` (permanent, e.g. not found) | ``failed``
               (transient; retried on the next run).
* ``files``    committed byte size of each raw ``*.jsonl.gz`` file. Anything past it was written
               by a run that died before committing and is truncated on startup.
* ``rated_counts``  rated contests per handle, accumulated from ``contest.ratingChanges``.
* ``meta``     small key/value facts (crawl start time = crawl date C).

Each raw append and its item/file bookkeeping are committed in one transaction.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path

OK = "ok"
SKIPPED = "skipped"
FAILED = "failed"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS stages (name TEXT PRIMARY KEY, done_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS items (
    kind TEXT NOT NULL,
    key TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('ok', 'skipped', 'failed')),
    attempts INTEGER NOT NULL DEFAULT 0,
    n_records INTEGER,
    detail TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (kind, key)
);
CREATE TABLE IF NOT EXISTS files (name TEXT PRIMARY KEY, committed_size INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS rated_counts (handle TEXT PRIMARY KEY, n INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Checkpoint:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._db = sqlite3.connect(path, isolation_level=None)  # explicit transactions
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        self._db.close()

    # ------------------------------------------------------------------ meta
    def get_meta(self, key: str) -> str | None:
        row = self._db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return None if row is None else str(row[0])

    def set_meta(self, key: str, value: str) -> None:
        self._db.execute(
            "INSERT INTO meta(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    # ------------------------------------------------------------------ files
    def committed_size(self, name: str) -> int:
        row = self._db.execute(
            "SELECT committed_size FROM files WHERE name = ?", (name,)
        ).fetchone()
        return 0 if row is None else int(row[0])

    def committed_files(self) -> dict[str, int]:
        rows = self._db.execute("SELECT name, committed_size FROM files").fetchall()
        return {str(n): int(s) for n, s in rows}

    def _commit_file(self, name: str, size: int) -> None:
        self._db.execute(
            "INSERT INTO files(name, committed_size) VALUES (?, ?) "
            "ON CONFLICT(name) DO UPDATE SET committed_size = excluded.committed_size",
            (name, size),
        )

    # ------------------------------------------------------------------ stages
    def stage_done(self, name: str) -> bool:
        return (
            self._db.execute("SELECT 1 FROM stages WHERE name = ?", (name,)).fetchone() is not None
        )

    def complete_stage(
        self, name: str, *, file: str | None = None, size: int | None = None
    ) -> None:
        with self._tx():
            if file is not None and size is not None:
                self._commit_file(file, size)
            self._db.execute(
                "INSERT OR REPLACE INTO stages(name, done_at) VALUES (?, ?)", (name, _now())
            )

    # ------------------------------------------------------------------ items
    def status(self, kind: str, key: str) -> str | None:
        row = self._db.execute(
            "SELECT status FROM items WHERE kind = ? AND key = ?", (kind, key)
        ).fetchone()
        return None if row is None else str(row[0])

    def pending(self, kind: str, keys: Sequence[str]) -> list[str]:
        """Keys not yet ``ok``/``skipped`` (new or previously failed), in the given order."""
        finished = {
            str(k)
            for (k,) in self._db.execute(
                "SELECT key FROM items WHERE kind = ? AND status IN ('ok', 'skipped')", (kind,)
            )
        }
        return [k for k in keys if k not in finished]

    def record_ok(
        self,
        kind: str,
        key: str,
        *,
        n_records: int,
        file: str,
        size: int,
        rated_handles: Iterable[str] = (),
    ) -> None:
        with self._tx():
            self._commit_file(file, size)
            self._db.executemany(
                "INSERT INTO rated_counts(handle, n) VALUES (?, 1) "
                "ON CONFLICT(handle) DO UPDATE SET n = n + 1",
                ((h,) for h in rated_handles),
            )
            self._upsert_item(kind, key, OK, n_records, None)

    def record_skipped(self, kind: str, key: str, detail: str) -> None:
        with self._tx():
            self._upsert_item(kind, key, SKIPPED, None, detail)

    def record_failed(self, kind: str, key: str, detail: str) -> None:
        with self._tx():
            self._upsert_item(kind, key, FAILED, None, detail)

    def _upsert_item(
        self, kind: str, key: str, status: str, n_records: int | None, detail: str | None
    ) -> None:
        self._db.execute(
            "INSERT INTO items(kind, key, status, attempts, n_records, detail, updated_at) "
            "VALUES (?, ?, ?, 1, ?, ?, ?) "
            "ON CONFLICT(kind, key) DO UPDATE SET status = excluded.status, "
            "attempts = items.attempts + 1, n_records = excluded.n_records, "
            "detail = excluded.detail, updated_at = excluded.updated_at",
            (kind, key, status, n_records, detail, _now()),
        )

    def counts(self, kind: str) -> dict[str, int]:
        rows = self._db.execute(
            "SELECT status, COUNT(*) FROM items WHERE kind = ? GROUP BY status", (kind,)
        ).fetchall()
        out = {OK: 0, SKIPPED: 0, FAILED: 0}
        out.update({str(s): int(n) for s, n in rows})
        return out

    def rated_counts(self) -> dict[str, int]:
        return {str(h): int(n) for h, n in self._db.execute("SELECT handle, n FROM rated_counts")}

    # ------------------------------------------------------------------ helpers
    def _tx(self) -> _Transaction:
        return _Transaction(self._db)


class _Transaction:
    def __init__(self, db: sqlite3.Connection) -> None:
        self._db = db

    def __enter__(self) -> None:
        self._db.execute("BEGIN IMMEDIATE")

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._db.execute("COMMIT" if exc_type is None else "ROLLBACK")
