"""Ranking metrics vs ``sklearn.metrics.ndcg_score`` and the user bootstrap (task 25)."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import ndcg_score

from cpcoach_ml.evaluate.ranking_metrics import (
    UserBootstrap,
    ndcg_at_k,
    per_query_metrics,
    recall_at_k,
    summarize_methods,
)


@pytest.mark.parametrize("seed", range(40))
def test_ndcg_matches_sklearn_with_ties(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 60))
    grades = rng.choice(4, size=n, p=[0.8, 0.07, 0.07, 0.06])
    # Coarse scores so ties are frequent (B1-like integer counts) on half the seeds.
    score = rng.integers(0, 6, n).astype(float) if seed % 2 else rng.normal(size=n)
    for k in (1, 5, 10, 100):
        expected = ndcg_score([np.exp2(grades) - 1], [score], k=k) if grades.any() else 0.0
        assert ndcg_at_k(grades, score, k) == pytest.approx(expected, abs=1e-12)


def test_ndcg_hand_example() -> None:
    # Ranked order: grade 0, 3, 1 -> DCG = 7/log2(3) + 1/log2(4); ideal = 7 + 1/log2(3).
    got = ndcg_at_k([3, 0, 1], [0.5, 0.9, 0.1], 10)
    assert got == pytest.approx((7 / np.log2(3) + 0.5) / (7 + 1 / np.log2(3)))
    assert ndcg_at_k([0, 0], [1.0, 2.0], 10) == 0.0
    assert ndcg_at_k([2, 0], [1.0, 1.0], 1) == pytest.approx(0.5)  # tie: half the time first


def test_recall_with_ties_and_missed_positives() -> None:
    grades = np.array([1, 0, 0, 2])
    assert recall_at_k(grades, np.array([4.0, 3, 2, 1]), 2, 2) == pytest.approx(0.5)
    # All tied: expected positives in the top 2 of 4 = 2 * 2/4 = 1, out of 4 positives total
    # (two of which candidate generation missed).
    assert recall_at_k(grades, np.zeros(4), 2, 4) == pytest.approx(0.25)
    assert recall_at_k(grades, np.zeros(4), 2, 0) == 0.0


def test_per_query_metrics_groups() -> None:
    y = np.array([1, 0, 0, 0, 2], dtype=np.int8)
    s = np.array([0.1, 0.9, 0.5, 0.2, 0.3])
    m = per_query_metrics(y, s, np.array([0, 2, 3, 5]), np.array([1, 0, 3]), 10)
    assert m.ndcg[1] == 0.0 and m.recall[1] == 0.0
    assert m.ndcg[0] == pytest.approx(ndcg_at_k([1, 0], [0.1, 0.9], 10))
    assert m.recall[2] == pytest.approx(1 / 3)


def test_user_bootstrap_ci_and_pairing() -> None:
    rng = np.random.default_rng(0)
    users = np.repeat(np.arange(300), rng.integers(1, 6, 300))
    a = rng.random(len(users))
    b = a - 0.05 + 0.01 * rng.normal(size=len(users))  # a beats b by ~0.05, tiny noise
    boot = UserBootstrap(users, resamples=500, seed=1)
    est = boot.estimate(a)
    assert est.lo < est.mean < est.hi
    assert est.mean == pytest.approx(a.mean())
    diff = boot.paired(a, b)
    assert diff.lo > 0.04 and diff.hi < 0.06  # pairing removes the between-user variance
    unpaired_width = (boot.estimate(a).hi - boot.estimate(a).lo) + (
        boot.estimate(b).hi - boot.estimate(b).lo
    )
    assert diff.hi - diff.lo < unpaired_width / 5
    # Resampling is by user: duplicating a user's queries does not shrink the CI to zero.
    one_user = UserBootstrap(np.zeros(50, dtype=int), resamples=100, seed=1)
    e = one_user.estimate(rng.random(50))
    assert e.lo == pytest.approx(e.hi)


def test_summarize_methods_shape() -> None:
    y = np.array([1, 0, 2, 0], dtype=np.int8)
    q_start = np.array([0, 2, 4])
    n_rel = np.array([1, 1])
    m1 = per_query_metrics(y, np.array([1.0, 0, 1, 0]), q_start, n_rel, 10)
    m2 = per_query_metrics(y, np.array([0.0, 1, 0, 1]), q_start, n_rel, 10)
    out = summarize_methods(
        [0, 1], {"good": m1, "bad": m2}, pairs=[("good", "bad")], resamples=20, seed=0
    )
    assert out["methods"]["good"]["ndcg"]["mean"] == 1.0
    assert out["differences"]["good-bad"]["ndcg"]["mean"] > 0
