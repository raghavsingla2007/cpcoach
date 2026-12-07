"""Versioned Parquet snapshot built from the raw crawl (PLAN.md §4, roadmap task 9)."""

from .snapshot import SnapshotError, SnapshotResult, build_snapshot, latest_snapshot

__all__ = ["SnapshotError", "SnapshotResult", "build_snapshot", "latest_snapshot"]
