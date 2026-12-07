"""Problem popularity **as of T**: how many sampled users had solved each problem by T.

Live ``solvedCount`` from Codeforces counts solves made after T and would leak the future
(PLAN.md §5.4), so popularity is computed from the crawl's own submissions:

* offline, ``SolveTimes`` keeps every sampled user's first-solve time per catalog row and
  answers ``counts_at(T)`` exactly;
* online, the export freezes ``counts_at(C)`` into ``problem_stats.npz`` and the API uses
  those counts for every T >= C (``SolveTimes.frozen``): the numbers training saw at the end
  of the crawl, never newer ones.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class SolveTimes:
    """One entry per (sampled user, solved problem): catalog row and first-solve time."""

    n_rows: int
    rows: npt.NDArray[np.int64]
    times: npt.NDArray[np.int64]
    frozen_at: int | None = None  # set for counts-only data (serving)

    @classmethod
    def build(cls, n_rows: int, solves: Iterable[tuple[int, int]]) -> SolveTimes:
        """From ``(catalog row, first-solve time)`` pairs, one per (user, problem)."""
        pairs = np.array(list(solves), dtype=np.int64).reshape(-1, 2)
        if len(pairs) and (pairs[:, 0].min() < 0 or pairs[:, 0].max() >= n_rows):
            raise ValueError("catalog row out of range")
        return cls(n_rows=n_rows, rows=pairs[:, 0].copy(), times=pairs[:, 1].copy())

    @classmethod
    def frozen(cls, counts: npt.NDArray[np.int64], at: int) -> SolveTimes:
        """Counts as of ``at`` only (``problem_stats.npz``); valid for T >= ``at``."""
        rows = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
        return cls(
            n_rows=len(counts),
            rows=rows,
            times=np.full(len(rows), at, dtype=np.int64),
            frozen_at=at,
        )

    def counts_at(self, t: int) -> npt.NDArray[np.int64]:
        """Solves with time <= t, per catalog row."""
        if self.frozen_at is not None and t < self.frozen_at:
            raise ValueError("frozen popularity only answers T >= the freeze time")
        out: npt.NDArray[np.int64] = np.bincount(
            self.rows[self.times <= t], minlength=self.n_rows
        ).astype(np.int64)
        return out
