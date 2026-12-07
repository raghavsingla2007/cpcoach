"""Read a snapshot into the storage-agnostic ``cpcoach_core`` records (the *offline* path).

The API builds the same records from Postgres (``cpcoach_api.repositories.history``); the
train/serve parity test checks that both paths give identical features.

Problem keys are the snapshot's ``problem_key`` strings (``"1234A"``).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from cpcoach_core.attempts import SubmissionRecord
from cpcoach_core.problems import ProblemCatalog, ProblemRecord
from cpcoach_core.rating_history import RatingChangeRecord

from .snapshot import SNAPSHOT_MANIFEST

SUBMISSION_COLUMNS = (
    "handle",
    "id",
    "contest_id",
    "problem_key",
    "created_at",
    "participant_type",
    "verdict",
)


@dataclass(frozen=True)
class UserData:
    """Everything the point-in-time code needs about one sampled handle."""

    handle: str
    submissions: list[SubmissionRecord[str]]
    rating_changes: list[RatingChangeRecord]


def read_manifest(snapshot_dir: Path) -> dict[str, Any]:
    manifest: dict[str, Any] = json.loads((snapshot_dir / SNAPSHOT_MANIFEST).read_text("utf-8"))
    return manifest


def problem_records(problems: pl.DataFrame, contests: pl.DataFrame) -> list[ProblemRecord[str]]:
    """Catalog records (contest name/start joined by contest id); ``ProblemCatalog.build``
    puts them in canonical order."""
    joined = (
        problems.select("problem_key", "contest_id", "index", "rating", "tags")
        .join(
            contests.select(
                pl.col("id").alias("contest_id"),
                pl.col("name").alias("contest_name"),
                pl.col("start_time").alias("contest_start"),
            ),
            on="contest_id",
            how="left",
        )
        .sort("problem_key")
    )
    return [
        ProblemRecord(
            key=r["problem_key"],
            contest_id=r["contest_id"],
            index=r["index"],
            rating=r["rating"],
            tags=r["tags"] or [],
            contest_name=r["contest_name"],
            contest_start=r["contest_start"],
        )
        for r in joined.iter_rows(named=True)
    ]


def load_catalog(snapshot_dir: Path) -> ProblemCatalog[str]:
    return ProblemCatalog.build(
        problem_records(
            pl.read_parquet(snapshot_dir / "problems.parquet"),
            pl.read_parquet(snapshot_dir / "contests.parquet"),
        )
    )


def sampled_handles(snapshot_dir: Path) -> list[str]:
    users = pl.read_parquet(snapshot_dir / "users.parquet", columns=["handle"])
    return sorted(users["handle"].to_list())


def iter_users(snapshot_dir: Path, handles: list[str] | None = None) -> Iterator[UserData]:
    """``UserData`` per sampled handle (sorted by handle), optionally only ``handles``."""
    wanted = sampled_handles(snapshot_dir) if handles is None else sorted(set(handles))
    hs = pl.DataFrame({"handle": wanted})
    subs = (
        pl.scan_parquet(snapshot_dir / "submissions.parquet")
        .select(SUBMISSION_COLUMNS)
        .join(hs.lazy(), on="handle", how="semi")
        .collect()
        .partition_by("handle", as_dict=True)
    )
    changes = (
        pl.scan_parquet(snapshot_dir / "rating_changes.parquet")
        .select("handle", "contest_id", "rated_at", "old_rating", "new_rating")
        .join(hs.lazy(), on="handle", how="semi")
        .collect()
        .partition_by("handle", as_dict=True)
    )
    for handle in wanted:
        s = subs.get((handle,))
        r = changes.get((handle,))
        yield UserData(
            handle=handle,
            submissions=[] if s is None else submission_records(s),
            rating_changes=[] if r is None else rating_change_records(r),
        )


def submission_records(df: pl.DataFrame) -> list[SubmissionRecord[str]]:
    return [
        SubmissionRecord(
            id=sid,
            problem=key,
            contest_id=cid,
            created_at=t,
            participant_type=ptype,
            verdict=verdict,
        )
        for sid, cid, key, t, ptype, verdict in zip(
            df["id"].to_list(),
            df["contest_id"].to_list(),
            df["problem_key"].to_list(),
            df["created_at"].to_list(),
            df["participant_type"].to_list(),
            df["verdict"].to_list(),
            strict=True,
        )
    ]


def rating_change_records(df: pl.DataFrame) -> list[RatingChangeRecord]:
    return [
        RatingChangeRecord(contest_id=c, rated_at=t, old_rating=o, new_rating=n)
        for c, t, o, n in zip(
            df["contest_id"].to_list(),
            df["rated_at"].to_list(),
            df["old_rating"].to_list(),
            df["new_rating"].to_list(),
            strict=True,
        )
    ]
