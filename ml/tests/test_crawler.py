from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from cpcoach_cf_client import CodeforcesClient
from cpcoach_ml.cli import app
from cpcoach_ml.crawl.checkpoint import Checkpoint
from cpcoach_ml.crawl.config import CrawlConfig
from cpcoach_ml.crawl.crawler import CHECKPOINT_FILE, Crawler
from cpcoach_ml.crawl.rawstore import iter_records

MID = {"u03", "u04", "u05", "u06", "u07"}


NOW = 1_790_000_000  # same crawl start as the conftest fixtures


def crawler(cfg: CrawlConfig, client: CodeforcesClient, *, limit: int | None = None) -> Crawler:
    return Crawler(cfg, client, cfg.out_dir, limit=limit, clock=lambda: float(NOW))


def manifest(cfg: CrawlConfig) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((cfg.out_dir / "manifest.json").read_text("utf-8"))
    return data


def sample_handles(cfg: CrawlConfig) -> list[str]:
    data = json.loads((cfg.out_dir / "sample.json").read_text("utf-8"))
    return [u["handle"] for u in data["users"]]


def raw_keys(cfg: CrawlConfig, name: str) -> list[str | None]:
    return [r["key"] for r in iter_records(cfg.out_dir / f"{name}.jsonl.gz")]


def item_rows(cfg: CrawlConfig, kind: str) -> dict[str, tuple[str, str | None]]:
    cp = Checkpoint(cfg.out_dir / CHECKPOINT_FILE)
    rows = cp._db.execute("SELECT key, status, detail FROM items WHERE kind = ?", (kind,))
    out = {k: (s, d) for k, s, d in rows}
    cp.close()
    return out


async def test_full_crawl(config: CrawlConfig, cf_client: CodeforcesClient, world: Any) -> None:
    result = await crawler(config, cf_client).run()

    assert result.status == "complete"
    # Only finished contests since 2019, newest first; 50 (2017) and 106 (upcoming) are excluded.
    assert world.calls_for("contest.ratingChanges") == ["105", "104", "103", "102", "101"]
    sample = sample_handles(config)
    assert len(sample) == 8
    assert not {"offline", "newbie", "unrated"} & set(sample)
    assert world.calls_for("user.status") == sample
    assert [m for m, _ in world.calls].count("user.ratedList") == 1
    assert [m for m, _ in world.calls].count("problemset.problems") == 1

    # Raw responses are stored verbatim (fields the typed models drop are kept).
    rated = next(iter_records(config.out_dir / "rated_list.jsonl.gz"))
    assert rated["method"] == "user.ratedList" and rated["result"] == world.users
    assert raw_keys(config, "user_status") == sample
    assert raw_keys(config, "rating_changes") == ["105", "103", "102", "101"]
    # Contest without rating changes is a permanent skip, not a failure.
    assert item_rows(config, "rating_changes")["104"][0] == "skipped"

    m = manifest(config)
    assert m["status"] == "complete"
    assert m["crawl_date"] == "2026-09-21T14:13:20+00:00"
    assert m["crawl_finished_at"] is not None
    assert m["items"]["user_status"] == {"ok": 8, "skipped": 0, "failed": 0}
    assert m["sample"]["quotas"] == {"low": 2, "mid": 4, "high": 2}


async def test_resume_skips_finished_items(
    config: CrawlConfig, cf_client: CodeforcesClient, world: Any
) -> None:
    await crawler(config, cf_client).run()
    world.calls.clear()

    result = await crawler(config, cf_client).run()

    assert result.status == "complete"
    assert world.calls == []
    assert len(raw_keys(config, "user_status")) == 8  # nothing duplicated
    assert len(manifest(config)["runs"]) == 2


async def test_resume_reuses_saved_sample_even_if_config_changes(
    config: CrawlConfig, cf_client: CodeforcesClient, world: Any
) -> None:
    await crawler(config, cf_client).run()
    first = sample_handles(config)
    changed = replace(config, sample=replace(config.sample, seed=999))
    await crawler(changed, cf_client).run()
    assert sample_handles(config) == first


async def test_cancel_then_resume_continues(
    config: CrawlConfig, cf_client: CodeforcesClient, world: Any
) -> None:
    task: asyncio.Task[Any] | None = None

    def cancel_on_third_status(method: str, key: str | None) -> None:
        if method == "user.status" and len(world.calls_for("user.status")) == 3:
            assert task is not None
            task.cancel()  # like Ctrl+C: delivered at the next await

    world.on_call = cancel_on_third_status
    task = asyncio.create_task(crawler(config, cf_client).run())
    with pytest.raises(asyncio.CancelledError):
        await task

    assert manifest(config)["status"] == "interrupted"
    done_before = set(raw_keys(config, "user_status"))
    assert 1 <= len(done_before) <= 3

    world.on_call = None
    world.calls.clear()
    result = await crawler(config, cf_client).run()

    assert result.status == "complete"
    refetched = world.calls_for("user.status")
    assert not done_before & set(refetched)  # finished handles are not fetched again
    assert world.calls_for("contest.ratingChanges") == []  # that stage had finished
    assert sorted(raw_keys(config, "user_status")) == sorted(sample_handles(config))


async def test_not_found_handle_is_skipped_not_retried(
    config: CrawlConfig, cf_client: CodeforcesClient, world: Any
) -> None:
    world.not_found_handles = set(MID)
    result = await crawler(config, cf_client).run()

    assert result.status == "complete"
    skipped = {k for k, (s, _) in item_rows(config, "user_status").items() if s == "skipped"}
    assert skipped and skipped <= MID
    assert all(item_rows(config, "user_status")[h][1].startswith("not_found") for h in skipped)
    # Asked once each (no retry passes for a permanent error).
    assert all(world.calls_for("user.status").count(h) == 1 for h in skipped)

    world.calls.clear()
    await crawler(config, cf_client).run()
    assert world.calls_for("user.status") == []


async def test_transient_failures_retry_then_resume(
    config: CrawlConfig, cf_client: CodeforcesClient, world: Any
) -> None:
    world.unavailable_handles = set(MID)
    result = await crawler(config, cf_client).run()

    assert result.status == "incomplete"
    failing = {k for k, (s, _) in item_rows(config, "user_status").items() if s == "failed"}
    assert failing and failing <= MID
    # max_item_attempts=2 passes x client max_attempts=2 HTTP tries.
    assert all(world.calls_for("user.status").count(h) == 4 for h in failing)
    assert manifest(config)["items"]["user_status"]["failed"] == len(failing)

    world.unavailable_handles.clear()
    world.calls.clear()
    result = await crawler(config, cf_client).run()

    assert result.status == "complete"
    assert sorted(k for k in world.calls_for("user.status") if k) == sorted(failing)


async def test_aborts_after_consecutive_failures(
    tmp_path: Path, cf_client: CodeforcesClient, world: Any, config: CrawlConfig
) -> None:
    cfg = replace(config, abort_after_consecutive_failures=3)
    world.unavailable_handles = {u["handle"] for u in world.users}
    result = await crawler(cfg, cf_client).run()

    assert result.status == "aborted"
    assert len(set(world.calls_for("user.status"))) == 3
    assert manifest(cfg)["status"] == "aborted"


async def test_limit_crawls_prefix_of_sample_and_newest_contests(
    config: CrawlConfig, cf_client: CodeforcesClient, world: Any
) -> None:
    cfg = replace(config, sample=replace(config.sample, min_rated_contests=1))
    result = await crawler(cfg, cf_client, limit=3).run()

    assert result.status == "complete"
    assert world.calls_for("contest.ratingChanges") == ["105", "104", "103"]
    assert world.calls_for("user.status") == sample_handles(cfg)[:3]
    assert manifest(cfg)["limit"] == 3


def test_cli_no_resume_refuses_existing_checkpoint(tmp_path: Path) -> None:
    cfg_path = tmp_path / "configs" / "crawl.yaml"
    cfg_path.parent.mkdir()
    default = Path(__file__).parents[1] / "configs" / "default.yaml"
    cfg_path.write_text(default.read_text("utf-8"), "utf-8")
    raw = tmp_path / "data" / "raw"  # out_dir resolves relative to the config's parent dir
    raw.mkdir(parents=True)
    (raw / CHECKPOINT_FILE).write_bytes(b"")

    result = CliRunner().invoke(app, ["crawl", "--no-resume", "--config", str(cfg_path)])

    assert result.exit_code == 2
    assert (raw / CHECKPOINT_FILE).exists()  # never deletes data
