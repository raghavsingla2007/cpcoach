"""Resumable stratified training-data crawl (PLAN.md §4 "Training-data crawl").

Steps (each one resumes from the SQLite checkpoint):

1. ``user.ratedList`` (1 call): the sampling frame.
2. ``contest.list`` (1 call), then ``contest.ratingChanges`` for every finished non-gym contest
   since ``contests.since``. This runs *before* sampling because ``user.ratedList`` carries no
   contest count: the "≥ N rated contests" filter is computed from these rows (no extra calls).
3. Stratified sample, saved to ``sample.json``. Once saved it is never recomputed, so a
   resumed crawl always uses the same handles.
4. ``user.status`` per sampled handle.
5. ``problemset.problems`` (1 call).

``--limit N`` crawls only the first N sampled handles and the N most recent contests (the dry
run, written to a separate directory). Every call goes through one ``CodeforcesClient`` and
its single limiter. Handles/contests answered with "not found" (or any other permanent
``FAILED``) are recorded as ``skipped`` and never retried; transient failures are retried in
later passes and on the next run. Cancellation (Ctrl+C) stops at the next await; every
completed item is already committed, so rerunning the command continues where it stopped.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cpcoach_cf_client import (
    AsyncRateLimiter,
    CodeforcesAPIError,
    CodeforcesClient,
    CodeforcesError,
    CodeforcesNotFoundError,
)

from .checkpoint import FAILED, OK, SKIPPED, Checkpoint
from .config import CrawlConfig
from .progress import Progress
from .rawstore import RawStore, iter_records
from .sampling import SampleResult, eligible_candidates, stratified_sample

logger = logging.getLogger(__name__)

# Raw file names (``<name>.jsonl.gz``) double as stage/item kinds.
RATED_LIST = "rated_list"
CONTEST_LIST = "contest_list"
RATING_CHANGES = "rating_changes"
USER_STATUS = "user_status"
PROBLEMSET = "problemset"

CHECKPOINT_FILE = "checkpoint.sqlite"
SAMPLE_FILE = "sample.json"
MANIFEST_FILE = "manifest.json"
LOG_FILE = "crawl.log"


class CrawlAborted(Exception):
    """Too many consecutive transient failures: Codeforces looks down. Resume later."""


@dataclass(frozen=True)
class CrawlResult:
    status: str  # complete | incomplete | aborted
    manifest_path: Path


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).isoformat(timespec="seconds")


def _write_json_atomic(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", "utf-8")
    os.replace(tmp, path)


class Crawler:
    def __init__(
        self,
        cfg: CrawlConfig,
        client: CodeforcesClient,
        out_dir: Path,
        *,
        limit: int | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.cfg = cfg
        self.client = client
        self.out_dir = out_dir
        self.limit = limit
        self._clock = clock
        self._consecutive_failures = 0

    # ------------------------------------------------------------------ entry point
    async def run(self) -> CrawlResult:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        cp = Checkpoint(self.out_dir / CHECKPOINT_FILE)
        try:
            store = RawStore(self.out_dir, cp)
            store.recover()
            started = cp.get_meta("crawl_started_at")
            if started is None:
                started = str(int(self._clock()))
                cp.set_meta("crawl_started_at", started)
            self._start_ts = int(started)
            run_started = self._clock()
            logger.info(
                "crawl run starting",
                extra={
                    "out_dir": str(self.out_dir),
                    "limit": self.limit,
                    "crawl_date": _iso(self._start_ts),
                    "resumed": cp.stage_done(RATED_LIST),
                },
            )
            status = "failed"
            try:
                status = await self._run_steps(cp, store)
            except CrawlAborted as exc:
                status = "aborted"
                logger.error("crawl aborted; rerun later to resume", extra={"reason": str(exc)})
            except asyncio.CancelledError:
                status = "interrupted"
                logger.warning("crawl interrupted; rerun the same command to resume")
                raise
            finally:
                self._write_manifest(cp, status, run_started)
        finally:
            cp.close()
        return CrawlResult(status, self.out_dir / MANIFEST_FILE)

    async def _run_steps(self, cp: Checkpoint, store: RawStore) -> str:
        rated_params = {
            "activeOnly": _bool(self.cfg.rated_list_active_only),
            "includeRetired": _bool(self.cfg.rated_list_include_retired),
        }
        await self._one_shot(cp, store, RATED_LIST, "user.ratedList", rated_params)
        await self._one_shot(cp, store, CONTEST_LIST, "contest.list", {"gym": "false"})

        contest_ids = self._eligible_contest_ids()
        await self._items(
            cp,
            store,
            RATING_CHANGES,
            contest_ids,
            method="contest.ratingChanges",
            params_for=lambda key: {"contestId": key},
        )

        sample = self._load_or_create_sample(cp)
        handles = list(sample.handles[: self.limit] if self.limit else sample.handles)
        await self._items(
            cp,
            store,
            USER_STATUS,
            handles,
            method="user.status",
            params_for=lambda key: {"handle": key},
        )

        await self._one_shot(cp, store, PROBLEMSET, "problemset.problems", {})

        pending = len(cp.pending(RATING_CHANGES, contest_ids)) + len(
            cp.pending(USER_STATUS, handles)
        )
        if pending:
            logger.warning(
                "crawl incomplete; rerun to retry failed items", extra={"pending": pending}
            )
            return "incomplete"
        logger.info("crawl complete")
        return "complete"

    # ------------------------------------------------------------------ one-shot stages
    async def _one_shot(
        self, cp: Checkpoint, store: RawStore, name: str, method: str, params: dict[str, str]
    ) -> None:
        if cp.stage_done(name):
            logger.info("stage already done", extra={"stage": name})
            return
        logger.info("fetching", extra={"stage": name, "cf_method": method})
        t0 = self._clock()
        result = await self.client.call_raw(method, params)
        size = store.append(name, self._envelope(method, None, params, result))
        cp.complete_stage(name, file=name, size=size)
        n = len(result) if isinstance(result, list) else None
        logger.info(
            "stage finished",
            extra={
                "stage": name,
                "records": n,
                "bytes": size,
                "secs": round(self._clock() - t0, 1),
            },
        )

    # ------------------------------------------------------------------ per-item stages
    async def _items(
        self,
        cp: Checkpoint,
        store: RawStore,
        kind: str,
        keys: Sequence[str],
        *,
        method: str,
        params_for: Callable[[str], dict[str, str]],
    ) -> None:
        pending = cp.pending(kind, keys)
        progress = Progress(
            kind,
            total=len(keys),
            already_done=len(keys) - len(pending),
            every_seconds=self.cfg.progress_every_seconds,
        )
        logger.info(
            "stage starting", extra={"stage": kind, "total": len(keys), "todo": len(pending)}
        )
        for attempt in range(1, self.cfg.max_item_attempts + 1):
            if not pending:
                break
            if attempt > 1:
                logger.info(
                    "retrying failed items",
                    extra={"stage": kind, "pass": attempt, "n": len(pending)},
                )
            failed: list[str] = []
            for key in pending:
                outcome = await self._fetch_item(cp, store, kind, key, method, params_for(key))
                progress.record(outcome)
                if outcome == FAILED:
                    failed.append(key)
            pending = failed
        progress.log(final=True)

    async def _fetch_item(
        self,
        cp: Checkpoint,
        store: RawStore,
        kind: str,
        key: str,
        method: str,
        params: dict[str, str],
    ) -> str:
        try:
            result = await self.client.call_raw(method, params)
        except CodeforcesNotFoundError as exc:
            cp.record_skipped(kind, key, f"not_found: {exc.comment}")
            logger.info("skipped (not found)", extra={"stage": kind, "key": key})
            self._consecutive_failures = 0
            return SKIPPED
        except CodeforcesAPIError as exc:  # other permanent FAILED, e.g. no rating changes
            cp.record_skipped(kind, key, f"api_error: {exc.comment}")
            logger.info("skipped", extra={"stage": kind, "key": key, "comment": exc.comment})
            self._consecutive_failures = 0
            return SKIPPED
        except CodeforcesError as exc:  # unavailable after retries, schema, limiter timeout
            cp.record_failed(kind, key, f"{type(exc).__name__}: {exc}")
            self._consecutive_failures += 1
            logger.warning(
                "item failed",
                extra={"stage": kind, "key": key, "error": type(exc).__name__, "detail": str(exc)},
            )
            if self._consecutive_failures >= self.cfg.abort_after_consecutive_failures:
                raise CrawlAborted(f"{self._consecutive_failures} consecutive failures") from exc
            return FAILED

        self._consecutive_failures = 0
        rows = result if isinstance(result, list) else []
        rated_handles: set[str] = set()
        if kind == RATING_CHANGES:
            rated_handles = {
                r["handle"]
                for r in rows
                if isinstance(r, dict) and isinstance(r.get("handle"), str)
            }
        size = store.append(kind, self._envelope(method, key, params, result))
        cp.record_ok(
            kind, key, n_records=len(rows), file=kind, size=size, rated_handles=rated_handles
        )
        return OK

    # ------------------------------------------------------------------ derived inputs
    def _single_result(self, name: str) -> Any:
        for record in iter_records(self.out_dir / f"{name}.jsonl.gz"):
            return record["result"]
        raise RuntimeError(f"{name} is marked done but has no raw record")

    def _eligible_contest_ids(self) -> list[str]:
        since = self.cfg.contests_since_ts
        eligible: list[tuple[int, int]] = []  # (start time, contest id)
        for c in self._single_result(CONTEST_LIST):
            start, cid = c.get("startTimeSeconds"), c.get("id")
            if (
                c.get("phase") == "FINISHED"
                and isinstance(start, int)
                and isinstance(cid, int)
                and since <= start <= self._start_ts
            ):
                eligible.append((start, cid))
        eligible.sort(reverse=True)  # most recent first, so --limit takes the newest contests
        if self.limit:
            eligible = eligible[: self.limit]
        return [str(cid) for _, cid in eligible]

    def _load_or_create_sample(self, cp: Checkpoint) -> SampleResult:
        path = self.out_dir / SAMPLE_FILE
        if path.exists():
            sample = SampleResult.from_json(json.loads(path.read_text("utf-8")))
            if sample.seed != self.cfg.sample.seed:
                logger.warning(
                    "config seed differs from the saved sample; keeping the saved sample",
                    extra={"saved_seed": sample.seed, "config_seed": self.cfg.sample.seed},
                )
            logger.info("loaded saved sample", extra={"size": len(sample.handles)})
            return sample

        missing = cp.counts(RATING_CHANGES)[FAILED]
        if missing:
            logger.warning(
                "sampling with some contests missing; rated-contest counts may be low",
                extra={"missing_contests": missing},
            )
        users = self._single_result(RATED_LIST)
        stats: dict[str, int] = {}
        candidates = eligible_candidates(
            users, cp.rated_counts(), self.cfg.sample, now_ts=self._start_ts, stats=stats
        )
        stats["contests_missing"] = missing
        sample = stratified_sample(candidates, self.cfg.sample, stats=stats)
        _write_json_atomic(path, sample.to_json())
        logger.info(
            "sample saved",
            extra={
                "size": len(sample.handles),
                "eligible": stats.get("eligible", 0),
                "quotas": json.dumps(sample.quotas, separators=(",", ":")),
            },
        )
        if len(sample.handles) < self.cfg.sample.size:
            logger.warning(
                "fewer eligible users than the sample size",
                extra={"size": len(sample.handles), "wanted": self.cfg.sample.size},
            )
        return sample

    # ------------------------------------------------------------------ manifest
    def _envelope(
        self, method: str, key: str | None, params: dict[str, str], result: Any
    ) -> dict[str, Any]:
        return {
            "method": method,
            "key": key,
            "params": params,
            "fetched_at": int(self._clock()),
            "result": result,
        }

    def _write_manifest(self, cp: Checkpoint, status: str, run_started: float) -> None:
        now = self._clock()
        runs: list[dict[str, Any]] = json.loads(cp.get_meta("runs") or "[]")
        runs.append({"started_at": _iso(run_started), "ended_at": _iso(now), "status": status})
        cp.set_meta("runs", json.dumps(runs))
        if status == "complete" and cp.get_meta("crawl_finished_at") is None:
            cp.set_meta("crawl_finished_at", str(int(now)))
        finished = cp.get_meta("crawl_finished_at")

        sample_path = self.out_dir / SAMPLE_FILE
        sample_info: dict[str, Any] | None = None
        if sample_path.exists():
            data = json.loads(sample_path.read_text("utf-8"))
            sample_info = {k: data[k] for k in ("seed", "size", "population", "quotas", "stats")}

        manifest = {
            # The crawl date C: start of the first run. Point-in-time features use T <= C.
            "crawl_date": _iso(self._start_ts),
            "crawl_started_at": _iso(self._start_ts),
            "crawl_finished_at": None if finished is None else _iso(int(finished)),
            "status": status,
            "limit": self.limit,
            "stages": {
                name: cp.stage_done(name) for name in (RATED_LIST, CONTEST_LIST, PROBLEMSET)
            },
            "items": {kind: cp.counts(kind) for kind in (RATING_CHANGES, USER_STATUS)},
            "sample": sample_info,
            "files": {f"{name}.jsonl.gz": size for name, size in cp.committed_files().items()},
            "runs": runs,
            "config": self.cfg.to_json(),
        }
        _write_json_atomic(self.out_dir / MANIFEST_FILE, manifest)


def _bool(value: bool) -> str:
    return "true" if value else "false"


async def run_crawl(cfg: CrawlConfig, out_dir: Path, *, limit: int | None) -> CrawlResult:
    """Build the one client/limiter for this process and run the crawl."""
    limiter = AsyncRateLimiter(cfg.min_interval_seconds)
    async with CodeforcesClient(
        limiter=limiter, timeout=cfg.timeout_seconds, read_timeout=cfg.read_timeout_seconds
    ) as client:
        return await Crawler(cfg, client, out_dir, limit=limit).run()
