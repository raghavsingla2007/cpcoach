"""Periodic progress lines: done/total, outcome counts, call rate and ETA."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

logger = logging.getLogger("cpcoach_ml.crawl.progress")


def format_duration(seconds: float) -> str:
    s = max(0, round(seconds))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s"


class Progress:
    def __init__(
        self,
        stage: str,
        *,
        total: int,
        already_done: int,
        every_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.stage = stage
        self.total = total
        self.already_done = already_done
        self.ok = 0
        self.skipped = 0
        self.failed = 0  # failures so far this run (an item may fail then succeed in a later pass)
        self._every = every_seconds
        self._clock = clock
        self._start = clock()
        self._last_log = self._start

    @property
    def done(self) -> int:
        return self.already_done + self.ok + self.skipped

    def record(self, outcome: str) -> None:
        if outcome == "ok":
            self.ok += 1
        elif outcome == "skipped":
            self.skipped += 1
        else:
            self.failed += 1
        if self._clock() - self._last_log >= self._every:
            self.log()

    def eta_seconds(self) -> float | None:
        calls = self.ok + self.skipped + self.failed
        elapsed = self._clock() - self._start
        if calls == 0 or elapsed <= 0:
            return None
        return (self.total - self.done) / (calls / elapsed)

    def log(self, *, final: bool = False) -> None:
        self._last_log = self._clock()
        eta = self.eta_seconds()
        pct = 100.0 * self.done / self.total if self.total else 100.0
        logger.info(
            "stage finished" if final else "progress",
            extra={
                "stage": self.stage,
                "done": f"{self.done}/{self.total}",
                "pct": f"{pct:.1f}",
                "ok": self.ok,
                "skipped": self.skipped,
                "errors": self.failed,
                "elapsed": format_duration(self._clock() - self._start),
                "eta": "-" if eta is None or final else format_duration(eta),
            },
        )
