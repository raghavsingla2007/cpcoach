"""Ranking metrics with user-level bootstrap CIs (PLAN.md §5.5, roadmap task 25).

**Per query** (rows of a ``RankingSplit`` grouped by ``q_start``):

* ``NDCG@k`` over the query's candidates, gain ``2^grade - 1`` (LightGBM's lambdarank default
  label gain, so training and evaluation agree), discount ``1 / log2(rank + 1)``, normalised
  by the ideal ordering of the *candidates'* labels. A query whose candidates hold no positive
  scores 0 (as ``sklearn.metrics.ndcg_score`` does), so candidate-generation misses still
  count against every method equally.
* ``Recall@k``: positives (grade >= 1) in the top k / **all** of the query's graded positives,
  including those candidate generation missed (end-to-end: "how much of what the user went on
  to solve was in the list").
* **Ties** are averaged, exactly like ``sklearn.metrics.ndcg_score(ignore_ties=False)``: the
  expected value under a uniformly random order within tied scores. This matters for B1
  (integer popularity counts tie often) and makes the metrics independent of row order.
* Candidate recall: positives among the candidates / all positives (method-independent).

**Uncertainty.** Queries are grouped by user; a bootstrap resample draws users with
replacement and the statistic is the mean over the resampled users' queries. 95% percentile
intervals from ``resamples`` draws. **Paired** differences use the same draws for both
methods, so the user-level correlation between methods cancels.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


def _discounts(n: int, k: int) -> FloatArray:
    d = np.zeros(n, dtype=np.float64)
    m = min(n, k)
    d[:m] = 1.0 / np.log2(np.arange(2, m + 2))
    return d


def _tie_groups(score: FloatArray) -> tuple[IntArray, IntArray]:
    """(order by descending score, start position of each group of tied scores)."""
    order = np.argsort(-score, kind="stable")
    s = score[order]
    new = np.ones(len(s), dtype=np.bool_)
    new[1:] = s[1:] != s[:-1]
    return order.astype(np.int64), np.flatnonzero(new).astype(np.int64)


def tie_averaged_topk(values: FloatArray, score: FloatArray, weights: FloatArray) -> float:
    """sum_i weights[i] * E[values at position i], ties in ``score`` averaged."""
    if len(values) == 0:
        return 0.0
    order, starts = _tie_groups(score)
    v = values[order]
    group_mean = np.add.reduceat(v, starts) / np.diff(np.append(starts, len(v)))
    group_weight = np.add.reduceat(weights, starts)
    return float(group_mean @ group_weight)


def ndcg_at_k(grades: npt.ArrayLike, score: npt.ArrayLike, k: int) -> float:
    """NDCG@k of one query (exponential gain, tie-averaged; 0 if no positive)."""
    g = np.asarray(grades, dtype=np.float64)
    s = np.asarray(score, dtype=np.float64)
    gain = np.exp2(g) - 1.0
    disc = _discounts(len(g), k)
    ideal = float(np.sort(gain)[::-1] @ disc)
    if ideal <= 0.0:
        return 0.0
    return tie_averaged_topk(gain, s, disc) / ideal


def recall_at_k(grades: npt.ArrayLike, score: npt.ArrayLike, k: int, n_relevant: int) -> float:
    """Expected positives in the top k (ties averaged) / ``n_relevant`` (0 if none)."""
    if n_relevant <= 0:
        return 0.0
    g = np.asarray(grades, dtype=np.float64)
    s = np.asarray(score, dtype=np.float64)
    top = np.zeros(len(g), dtype=np.float64)
    top[: min(k, len(g))] = 1.0
    return tie_averaged_topk((g > 0).astype(np.float64), s, top) / n_relevant


@dataclass(frozen=True)
class QueryMetrics:
    """Per-query metric arrays of one scorer."""

    ndcg: FloatArray
    recall: FloatArray

    def as_dict(self) -> dict[str, FloatArray]:
        return {"ndcg": self.ndcg, "recall": self.recall}


def per_query_metrics(
    grades: npt.NDArray[np.int8],
    score: FloatArray,
    q_start: IntArray,
    n_relevant: IntArray,
    k: int,
) -> QueryMetrics:
    """NDCG@k and Recall@k for every query (``n_relevant``: all positives per query)."""
    nq = len(q_start) - 1
    ndcg = np.zeros(nq)
    recall = np.zeros(nq)
    for q in range(nq):
        a, b = int(q_start[q]), int(q_start[q + 1])
        ndcg[q] = ndcg_at_k(grades[a:b], score[a:b], k)
        recall[q] = recall_at_k(grades[a:b], score[a:b], k, int(n_relevant[q]))
    return QueryMetrics(ndcg=ndcg, recall=recall)


# --------------------------------------------------------------------------- bootstrap
@dataclass(frozen=True)
class Estimate:
    mean: float
    lo: float
    hi: float

    def to_json(self) -> dict[str, float]:
        return {"mean": self.mean, "lo": self.lo, "hi": self.hi}


class UserBootstrap:
    """Resamples users (with replacement); a statistic is the mean over their queries.

    The resample weights are drawn once, so every statistic and every difference computed from
    one ``UserBootstrap`` is paired.
    """

    def __init__(self, q_user: npt.ArrayLike, *, resamples: int, seed: int) -> None:
        users = np.asarray(q_user)
        self.uniq, self.index = np.unique(users, return_inverse=True)
        n_users = len(self.uniq)
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, n_users, size=(resamples, n_users))
        # weights[r, u] = how often user u was drawn in resample r.
        self.weights = np.zeros((resamples, n_users), dtype=np.float64)
        np.add.at(self.weights, (np.repeat(np.arange(resamples), n_users), draws.ravel()), 1.0)
        self.n_queries = np.bincount(self.index, minlength=n_users).astype(np.float64)
        self.resamples = resamples

    def _user_sums(self, values: FloatArray) -> FloatArray:
        out: FloatArray = np.bincount(self.index, weights=values, minlength=len(self.uniq))
        return out

    def distribution(self, values: FloatArray) -> FloatArray:
        """Bootstrap distribution of the per-query mean."""
        out: FloatArray = (self.weights @ self._user_sums(values)) / (self.weights @ self.n_queries)
        return out

    def estimate(self, values: FloatArray) -> Estimate:
        dist = self.distribution(values)
        return Estimate(
            mean=float(np.mean(values)),
            lo=float(np.percentile(dist, 2.5)),
            hi=float(np.percentile(dist, 97.5)),
        )

    def paired(self, a: FloatArray, b: FloatArray) -> Estimate:
        """Mean of a - b with a paired 95% CI (same resampled users for both)."""
        return self.estimate(a - b)


def summarize_methods(
    q_user: npt.ArrayLike,
    metrics: Mapping[str, QueryMetrics],
    *,
    pairs: Sequence[tuple[str, str]],
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    """``{"methods": {name: {metric: est}}, "differences": {"a-b": {metric: est}}}``."""
    boot = UserBootstrap(q_user, resamples=resamples, seed=seed)
    methods = {
        name: {m: boot.estimate(v).to_json() for m, v in qm.as_dict().items()}
        for name, qm in metrics.items()
    }
    diffs = {
        f"{a}-{b}": {
            m: boot.paired(metrics[a].as_dict()[m], metrics[b].as_dict()[m]).to_json()
            for m in ("ndcg", "recall")
        }
        for a, b in pairs
    }
    return {"methods": methods, "differences": diffs}
