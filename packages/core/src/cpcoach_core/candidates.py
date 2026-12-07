"""Candidate generation for a query (user u, anchor T) (PLAN.md §5.3).

Eligible problems: rated, from a contest that had started by T (a later contest's problems did
not exist at T), unsolved by u as of T, and not submitted to by u in the ``RECENT_DAYS`` (3)
days before T. From those:

1. **Upsolves** (problems of contests u took part in, contest or virtual, by T) are always
   included, up to ``MAX_UPSOLVE`` of them, most recent contest first. Upsolves far above the
   user are dropped (rating > R_u + ``ABOVE``, the top of the rating window): they are not
   "within reach" and would crowd the list (a user with a long contest history can have
   hundreds of unsolved contest problems).
2. The rest of the ``MAX_CANDIDATES`` (200) slots come from the **rating window**
   [R_u - 300, R_u + 500], which holds ~4,000 eligible problems, so a cheap **prefilter**
   picks which ones. The default, ``trending``, ranks by
   ``(1 + as-of-T solves) / max(1, days since the contest)``: practice concentrates on recent,
   popular rounds. It was chosen on **train** anchors only, where it recalled 18% of the
   positives against 10% for raw popularity and 7% for the B2 score (119 sampled queries;
   21% of positives come from contests held after T and are unreachable by construction).

The returned rows are sorted by catalog row, so downstream features and labels never depend on
the prefilter's internal order. R_u is ``UserState.rating`` (the skill estimate if unrated).
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from .baselines import b2_heuristic
from .problems import ProblemCatalog
from .user_state import UserState

BELOW = 300.0
ABOVE = 500.0
MAX_CANDIDATES = 200
MAX_UPSOLVE = 100
RECENT_DAYS = 3
DAY = 86_400

Prefilter = Literal["trending", "popularity", "heuristic"]


@dataclass(frozen=True)
class Candidates:
    rows: npt.NDArray[np.int64]  # catalog rows, ascending
    is_upsolve: npt.NDArray[np.bool_]
    n_eligible_window: int  # rating-window problems before the cap (for reporting)

    def __len__(self) -> int:
        return len(self.rows)


def eligible[P: Hashable](state: UserState[P], catalog: ProblemCatalog[P]) -> npt.NDArray[np.bool_]:
    recent = state.last_submit_at >= state.as_of - RECENT_DAYS * DAY
    with np.errstate(invalid="ignore"):
        existed = catalog.contest_start <= state.as_of  # NaN (unknown contest) -> False
    out: npt.NDArray[np.bool_] = ~np.isnan(catalog.rating) & existed & ~state.solved & ~recent
    return out


def generate_candidates[P: Hashable](
    state: UserState[P],
    catalog: ProblemCatalog[P],
    popularity: npt.NDArray[np.int64],
    *,
    prefilter: Prefilter = "trending",
    max_candidates: int = MAX_CANDIDATES,
    max_upsolve: int = MAX_UPSOLVE,
) -> Candidates:
    """``popularity``: as-of-T solve counts per catalog row (``SolveTimes.counts_at(T)``)."""
    ok = eligible(state, catalog)
    r = state.rating
    with np.errstate(invalid="ignore"):
        in_window = (catalog.rating >= r - BELOW) & (catalog.rating <= r + ABOVE)
        reachable = catalog.rating <= r + ABOVE

    ups = np.flatnonzero(ok & state.upsolve & reachable)
    # Most recent contest first; then problem letter; then row (unknown start = oldest).
    start = np.nan_to_num(catalog.contest_start[ups], nan=-np.inf)
    ups = ups[np.lexsort((ups, catalog.index_ordinal[ups], -start))][:max_upsolve]

    pool = np.flatnonzero(ok & in_window)
    pool = pool[~np.isin(pool, ups)]
    k = max(0, max_candidates - len(ups))
    chosen = _prefilter(state, catalog, popularity, pool, k, prefilter)

    rows = np.sort(np.concatenate([ups, chosen]))
    return Candidates(
        rows=rows,
        is_upsolve=state.upsolve[rows],
        n_eligible_window=int((ok & in_window).sum()),
    )


def _top(
    score: npt.NDArray[np.float64], rows: npt.NDArray[np.int64], k: int
) -> npt.NDArray[np.int64]:
    """Top-k rows by score, ties broken by row (deterministic)."""
    if k <= 0 or len(rows) == 0:
        return rows[:0]
    order = np.lexsort((rows, -score))
    out: npt.NDArray[np.int64] = rows[order[:k]]
    return out


def _prefilter[P: Hashable](
    state: UserState[P],
    catalog: ProblemCatalog[P],
    popularity: npt.NDArray[np.int64],
    pool: npt.NDArray[np.int64],
    k: int,
    how: Prefilter,
) -> npt.NDArray[np.int64]:
    pop = popularity[pool].astype(np.float64)
    if how == "trending":
        age_days = (state.as_of - catalog.contest_start[pool]) / DAY  # start <= T (eligible)
        return _top((1.0 + pop) / np.maximum(age_days, 1.0), pool, k)
    if how == "popularity":
        return _top(pop, pool, k)
    if how == "heuristic":
        return _top(b2_heuristic(state, catalog, pool), pool, k)
    raise ValueError(f"unknown prefilter {how!r}")
