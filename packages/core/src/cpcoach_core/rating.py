"""The Codeforces rating update (PLAN.md §5.8), after Mike Mirzayanov's published
``CodeforcesRatingCalculator`` (blog entry 20762), in integer arithmetic where it uses ints.

For one rated contest with participants (rating r_i, standings rank):

1. **Ranks**: participants tied in the standings all get the *worst* place of their tie group
   (``reassignRanks``).
2. **Seed** of i: ``1 + sum_{j != i} P(j beats i)``, with the Elo win probability
   ``P(a beats b) = 1 / (1 + 10^((r_b - r_a) / 400))``.
3. **Geometric mean** of seed and rank: ``m_i = sqrt(rank_i * seed_i)``.
4. **Needed rating**: the largest integer R in [1, 8000) whose seed against *all* participants
   (i included, ``getSeed`` with an extra contestant) is still >= m_i (binary search).
5. ``delta_i = (R_i - r_i) / 2`` (Java ``int`` division: truncation toward zero).
6. **Sum-zero**: every delta gets ``-sum(delta) / n - 1``.
7. **Top group**: the ``min(4 * round(sqrt(n)), n)`` highest-rated participants' deltas sum to
   about zero: everyone gets ``min(max(-sum_top / k, -10), 0)``.

The seed is a sum over participants, computed for every integer rating on the search grid with
a histogram of the pool's ratings (exactly the same sums, in a different order). The rating used
for **new accounts** (post-2020) is their effective rating (displayed + hidden offset,
``core.rating_history``); their displayed delta adds the bonus of that contest
(``displayed_delta``).

**First-time participants** are not in the published code's special cases, but the published
changes are reproduced only if they are rated separately: everyone else is rated in a pool
without them, and they are rated among all participants (``in_pool``; validated in
``ml/reports/rating_formula.md``).

``what_if`` inserts a user into a reference pool at hypothetical ranks (PLAN.md §5.8 what-if
table); the pool's own ranks are unknown there, so they are assumed to follow rating order.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .rating_history import NEW_ACCOUNT_OFFSET

MIN_RATING = 1
MAX_RATING = 8000  # binary search on [MIN_RATING, MAX_RATING)
TOP_GROUP_FACTOR = 4
TOP_GROUP_MAX_DECREASE = -10
# Bonus added to the displayed rating in the k-th rated contest (k = 0..5) of a new account.
NEW_ACCOUNT_BONUS: tuple[int, ...] = tuple(
    NEW_ACCOUNT_OFFSET[k] - NEW_ACCOUNT_OFFSET[k + 1] for k in range(len(NEW_ACCOUNT_OFFSET) - 1)
)

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]
_GRID = np.arange(MIN_RATING, MAX_RATING, dtype=np.float64)


def java_div(a: int, b: int) -> int:
    """Integer division truncating toward zero (Java ``/`` on ints)."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q


def _half_toward_zero(x: IntArray) -> IntArray:
    out: IntArray = np.where(x >= 0, x // 2, -((-x) // 2))
    return out


def win_probability(r_a: npt.ArrayLike, r_b: npt.ArrayLike) -> FloatArray:
    """P(a beats b)."""
    diff = np.asarray(r_b, dtype=np.float64) - np.asarray(r_a, dtype=np.float64)
    out: FloatArray = 1.0 / (1.0 + np.power(10.0, diff / 400.0))
    return out


def worst_place_ranks(standings_rank: Sequence[int] | IntArray) -> IntArray:
    """``reassignRanks``: every member of a tie group gets the group's worst (largest) place."""
    rank = np.asarray(standings_rank, dtype=np.int64)
    order = np.argsort(rank, kind="stable")
    sorted_rank = rank[order]
    # Place of the last member of each group of equal standings ranks (1-based).
    last = np.searchsorted(sorted_rank, sorted_rank, side="right")
    out = np.empty(len(rank), dtype=np.int64)
    out[order] = last
    return out


@dataclass(frozen=True)
class SeedTable:
    """``1 + sum_j P(j beats x)`` for every integer rating x on the search grid, over a pool."""

    values: IntArray  # distinct pool ratings
    counts: IntArray
    seed: FloatArray  # seed[x - MIN_RATING], strictly decreasing in x

    @classmethod
    def build(cls, ratings: Sequence[int] | IntArray) -> SeedTable:
        values, counts = np.unique(np.asarray(ratings, dtype=np.int64), return_counts=True)
        seed = np.ones(len(_GRID))
        # Chunks of the grid keep the (grid x distinct ratings) matrix small.
        for lo in range(0, len(_GRID), 1000):
            g = _GRID[lo : lo + 1000]
            seed[lo : lo + 1000] += win_probability(values[None, :], g[:, None]) @ counts
        return cls(values=values, counts=counts, seed=seed)

    def at(self, ratings: IntArray) -> FloatArray:
        """Seed of hypothetical contestants with these ratings against the whole pool."""
        r = np.asarray(ratings, dtype=np.int64)
        inside = (r >= MIN_RATING) & (r < MAX_RATING)
        out = np.empty(len(r))
        out[inside] = self.seed[r[inside] - MIN_RATING]
        if (~inside).any():  # off the grid (e.g. rating < 1): the sum itself
            off = r[~inside].astype(np.float64)
            out[~inside] = 1.0 + win_probability(self.values[None, :], off[:, None]) @ self.counts
        return out

    def rating_to_rank(self, rank: FloatArray) -> IntArray:
        """``getRatingToRank``: the binary search's answer for every target in ``rank``."""
        # seed is decreasing in rating: the answer is the largest x with seed(x) >= rank
        # (MIN_RATING if none), which is what the binary search returns on a monotone seed.
        ascending = self.seed[::-1]
        n_ge = len(ascending) - np.searchsorted(ascending, rank, side="left")
        out: IntArray = np.maximum(n_ge, 1).astype(np.int64) + (MIN_RATING - 1)
        return out


def compute_deltas(
    ratings: Sequence[int] | IntArray,
    standings_rank: Sequence[int] | IntArray,
    *,
    in_pool: Sequence[bool] | npt.NDArray[np.bool_] | None = None,
    table: SeedTable | None = None,
) -> IntArray:
    """Rating changes of one contest's rated participants (same order as the inputs).

    ``in_pool``: the participants rated within their own pool (default: everyone). If some are
    left out (first-time participants, ``first_timers_out_of_pool``), two calculations run:
    pool members are rated among the pool only, and the others among *all* participants. This
    two-pool rule is what matches Codeforces' published changes (``ml/reports/
    rating_formula.md``).
    ``table``: a prebuilt ``SeedTable`` of exactly the pool's ratings (reused by ``what_if``).
    """
    r = np.asarray(ratings, dtype=np.int64)
    std = np.asarray(standings_rank, dtype=np.int64)
    if len(r) == 0:
        return np.zeros(0, dtype=np.int64)
    pool = np.ones(len(r), dtype=np.bool_) if in_pool is None else np.asarray(in_pool, np.bool_)
    if pool.all() or not pool.any():
        return _deltas(r, std, table)
    out = _deltas(r, std, None)  # everyone: used for the participants outside the pool
    out[pool] = _deltas(r[pool], std[pool], table)
    return out


def _deltas(r: IntArray, std: IntArray, table: SeedTable | None) -> IntArray:
    """The published calculation over exactly these participants."""
    n = len(r)
    rank = worst_place_ranks(std)
    table = table or SeedTable.build(r)
    # Own seed is against everyone else: the table counts i itself, with P(i beats i) = 1/2.
    seed = table.at(r) - 0.5
    need = table.rating_to_rank(np.sqrt(rank.astype(np.float64) * seed))
    delta = _half_toward_zero(need - r)
    # Sum-zero: the total change is slightly negative.
    delta += java_div(-int(delta.sum()), n) - 1
    # Top group by rating (ties: better place first, like Java's stable sorts): its changes sum
    # to about zero, never by an increase.
    k = min(TOP_GROUP_FACTOR * round(math.sqrt(n)), n)
    top = np.lexsort((rank, -r))[:k]
    delta += min(max(java_div(-int(delta[top].sum()), k), TOP_GROUP_MAX_DECREASE), 0)
    return delta


def first_timers_out_of_pool(prior_contests: Sequence[int] | IntArray) -> npt.NDArray[np.bool_]:
    """The pool mask that matches Codeforces' published changes best (``ml/reports/
    rating_formula.md``): participants in their first rated contest are rated separately."""
    out: npt.NDArray[np.bool_] = np.asarray(prior_contests, dtype=np.int64) > 0
    return out


def displayed_delta(delta: int | IntArray, prior_contests: int | IntArray) -> IntArray:
    """Displayed change of a new-system account in its (k+1)-th rated contest
    (``prior_contests`` = k): the computed delta plus that contest's bonus."""
    k = np.asarray(prior_contests, dtype=np.int64)
    bonus = np.array([*NEW_ACCOUNT_BONUS, 0], dtype=np.int64)[np.minimum(k, len(NEW_ACCOUNT_BONUS))]
    out: IntArray = np.asarray(delta, dtype=np.int64) + bonus
    return out


# --------------------------------------------------------------------------- what-if
@dataclass(frozen=True)
class WhatIf:
    ranks: IntArray  # the requested ranks, clamped to [1, pool size + 1]
    deltas: IntArray  # displayed change at each rank (``bonus`` included)
    break_even_rank: int | None  # worst rank with delta >= 0 (None: never >= 0)
    pool_size: int


def what_if(
    pool_ratings: Sequence[int] | IntArray, rating: int, ranks: Sequence[int], *, bonus: int = 0
) -> WhatIf:
    """Estimated Δ for a user rated ``rating`` finishing at each of ``ranks`` among the pool.

    The pool's standings are unknown, so its members are assumed to finish in rating order
    (ties share a place); the user takes place ``rank`` and everyone from there on moves down
    one place. Ranks beyond the pool are clamped to the last place. ``rating`` is the user's
    effective rating; ``bonus`` (a new account's per-contest bonus, ``NEW_ACCOUNT_BONUS``) is
    added to the displayed change, and the break-even rank uses the displayed change.
    """
    pool = np.sort(np.asarray(pool_ratings, dtype=np.int64))[::-1]
    n = len(pool) + 1
    # Standings ranks of the pool by rating order (ties share the best place).
    pool_rank = np.searchsorted(-pool, -pool, side="left") + 1
    all_ratings = np.concatenate([[rating], pool])
    table = SeedTable.build(all_ratings)  # the same pool for every hypothetical place

    def delta_at(place: int) -> int:
        place = max(1, min(place, n))
        others = np.where(pool_rank >= place, pool_rank + 1, pool_rank)
        d = compute_deltas(all_ratings, np.concatenate([[place], others]), table=table)
        return int(d[0]) + bonus

    asked = np.array([max(1, min(int(k), n)) for k in ranks], dtype=np.int64)
    deltas = np.array([delta_at(int(k)) for k in asked], dtype=np.int64)
    # Δ decreases with the place: binary search for the worst place with Δ >= 0.
    lo, hi = 1, n
    if delta_at(1) < 0:
        return WhatIf(asked, deltas, None, len(pool))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if delta_at(mid) >= 0:
            lo = mid
        else:
            hi = mid - 1
    return WhatIf(asked, deltas, lo, len(pool))
