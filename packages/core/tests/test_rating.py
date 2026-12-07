"""``core.rating`` (PLAN.md §5.8): exact agreement with a line-by-line port of the published Java
calculator, reproduction of a real contest (recorded fixture), new-account handling, what-if."""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import numpy as np
import pytest

from cpcoach_core.rating import (
    NEW_ACCOUNT_BONUS,
    compute_deltas,
    displayed_delta,
    first_timers_out_of_pool,
    java_div,
    what_if,
    worst_place_ranks,
)
from cpcoach_core.rating_history import NEW_ACCOUNT_OFFSET

FIXTURES = Path(__file__).parent / "fixtures" / "cf"
CONTEST = 2268  # Codeforces Round 1124 (Div. 1): 656 rated participants


# --------------------------------------------------------------------------- reference port
def java_reference(ratings: list[int], ranks: list[int]) -> list[int]:
    """Mike Mirzayanov's CodeforcesRatingCalculator, ported loop by loop (O(n^2))."""
    n = len(ratings)

    def p(ra: float, rb: float) -> float:  # P(a beats b)
        return 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))

    # reassignRanks: sort by points (= -standings rank) desc; ties get the worst place.
    order = sorted(range(n), key=lambda i: ranks[i])
    place = [0] * n
    first = 0
    for i in range(1, n + 1):
        if i == n or ranks[order[i]] != ranks[order[first]]:
            for j in range(first, i):
                place[order[j]] = i
            first = i
    seed = [1.0 + sum(p(ratings[j], ratings[i]) for j in range(n) if j != i) for i in range(n)]

    def get_seed(rating: int) -> float:
        return 1.0 + sum(p(ratings[j], rating) for j in range(n))

    delta = [0] * n
    for i in range(n):
        mid = math.sqrt(place[i] * seed[i])
        left, right = 1, 8000
        while right - left > 1:
            m = (left + right) // 2
            if get_seed(m) < mid:
                right = m
            else:
                left = m
        delta[i] = java_div(left - ratings[i], 2)
    inc = java_div(-sum(delta), n) - 1
    delta = [d + inc for d in delta]
    by_rating = sorted(order, key=lambda i: -ratings[i])  # stable: ties keep place order
    k = min(4 * round(math.sqrt(n)), n)
    s = sum(delta[i] for i in by_rating[:k])
    inc = min(max(java_div(-s, k), -10), 0)
    return [d + inc for d in delta]


@pytest.mark.parametrize("seed", range(12))
def test_matches_the_published_calculator_exactly(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 160))
    ratings = rng.integers(300, 3600, n).tolist()
    # Standings correlated with rating, with ties.
    perf = np.array(ratings) + rng.normal(0, 400, n)
    ranks = (np.argsort(np.argsort(-np.round(perf, -2))) + 1).tolist()
    score = np.round(perf, -2)
    ranks = [1 + int((score > s).sum()) for s in score]  # standings rank: ties share the best
    assert compute_deltas(ratings, ranks).tolist() == java_reference(ratings, ranks)


def test_java_division_and_ties() -> None:
    assert [java_div(7, 2), java_div(-7, 2), java_div(-1, 3), java_div(6, -4)] == [3, -3, 0, -1]
    assert worst_place_ranks([1, 2, 2, 4, 4, 4, 7]).tolist() == [1, 3, 3, 6, 6, 6, 7]
    assert worst_place_ranks([3, 1, 3]).tolist() == [3, 1, 3]


def test_new_account_bonuses() -> None:
    assert NEW_ACCOUNT_BONUS == (500, 350, 250, 150, 100, 50)
    assert displayed_delta(np.array([10, 10, 10]), np.array([0, 5, 9])).tolist() == [510, 60, 10]
    assert first_timers_out_of_pool([0, 1, 7]).tolist() == [False, True, True]


# --------------------------------------------------------------------------- real contest
def load_contest() -> tuple[dict[str, np.ndarray], dict[str, dict[str, object]]]:
    body = json.loads(gzip.decompress((FIXTURES / f"contest.ratingChanges.{CONTEST}.json.gz")
                                      .read_bytes()))  # fmt: skip
    rows = body["result"]
    side = json.loads((FIXTURES / f"contest.ratingChanges.{CONTEST}.participants.json").read_text())
    cols = {
        "handle": np.array([r["handle"] for r in rows]),
        "rank": np.array([r["rank"] for r in rows]),
        "old": np.array([r["oldRating"] for r in rows]),
        "new": np.array([r["newRating"] for r in rows]),
    }
    return cols, side["participants"]


def test_reproduces_a_real_contest() -> None:
    """Recorded with `cpcoach-ml record-rating-fixture --contest-id 2268` (cpcoach_cf_client).
    Thresholds match ml/reports/rating_formula.md for this contest."""
    c, info = load_contest()
    assert len(c["rank"]) == 656
    new_account = np.array([bool(info[h]["new_account"]) for h in c["handle"]])
    prior = np.array([int(info[h]["prior"]) for h in c["handle"]])  # type: ignore[call-overload]
    offset = np.array(NEW_ACCOUNT_OFFSET)
    eff = np.where(new_account, c["old"] + offset[np.minimum(prior, 6)], c["old"])
    d = compute_deltas(eff, c["rank"], in_pool=first_timers_out_of_pool(prior))
    pred = np.where(new_account, displayed_delta(d, prior), d)
    err = pred - (c["new"] - c["old"])
    established = prior >= 6
    assert np.abs(err[established]).mean() < 0.6
    assert (err[established] == 0).mean() > 0.65
    assert (np.abs(err) <= 2).mean() > 0.95


# --------------------------------------------------------------------------- what-if
def test_what_if_is_monotone_with_a_consistent_break_even() -> None:
    rng = np.random.default_rng(3)
    pool = rng.normal(1500, 350, 3000).round().astype(int).clip(100, 3800)
    ranks = [1, 10, 50, 100, 250, 500, 1000, 2000, 5000, 10000]
    w = what_if(pool, 1600, ranks)
    assert w.pool_size == 3000
    assert w.ranks.tolist() == [1, 10, 50, 100, 250, 500, 1000, 2000, 3001, 3001]  # clamped
    assert all(a >= b for a, b in zip(w.deltas, w.deltas[1:], strict=False))
    assert w.deltas[0] > 100 and w.deltas[-1] < -50
    assert w.break_even_rank is not None
    be = w.break_even_rank
    again = what_if(pool, 1600, [be, be + 1])
    assert again.deltas[0] >= 0 > again.deltas[1]
    # A 1600 lands around the middle of a 1500-centred pool.
    assert 1000 < be < 2000
    # A much stronger user must place better to break even.
    assert what_if(pool, 2400, [1]).break_even_rank is not None
    assert what_if(pool, 2400, [1]).break_even_rank < be  # type: ignore[operator]


def test_what_if_bonus_shifts_table_and_break_even() -> None:
    rng = np.random.default_rng(4)
    pool = rng.normal(1500, 350, 2000).round().astype(int).clip(100, 3800)
    base = what_if(pool, 1100, [1, 500, 1500])
    boosted = what_if(pool, 1100, [1, 500, 1500], bonus=350)
    assert (boosted.deltas - base.deltas).tolist() == [350, 350, 350]
    assert boosted.break_even_rank is not None and base.break_even_rank is not None
    assert boosted.break_even_rank > base.break_even_rank
