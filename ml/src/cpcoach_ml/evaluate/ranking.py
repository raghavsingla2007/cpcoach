"""Evaluate rankers on a ``RankingSplit`` (PLAN.md §5.5): B1, B2, B3 and (task 26) the LTR model.

All methods score the **same queries and candidates**; metrics, CIs and paired differences come
from ``ranking_metrics``. Slices are by the user's rating R_u at T (``RATING_BANDS``, the same
bands as ``skill.md``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from ..train.queries import RankingSplit
from .ranking_metrics import QueryMetrics, UserBootstrap, per_query_metrics, summarize_methods

RATING_BANDS: tuple[tuple[float | None, float | None], ...] = (
    (None, 1200),
    (1200, 1600),
    (1600, 1900),
    (1900, 2100),
    (2100, 2400),
    (2400, None),
)

FloatArray = npt.NDArray[np.float64]


def band_name(lo: float | None, hi: float | None) -> str:
    return f"{'' if lo is None else int(lo)}-{'' if hi is None else int(hi)}"


def band_mask(rating: FloatArray, lo: float | None, hi: float | None) -> npt.NDArray[np.bool_]:
    m = np.ones(len(rating), dtype=np.bool_)
    if lo is not None:
        m &= rating >= lo
    if hi is not None:
        m &= rating < hi
    return m


def baseline_scores(split: RankingSplit) -> dict[str, FloatArray]:
    return {"B1": split.b1, "B2": split.b2, "B3": split.b3}


def candidate_recall(split: RankingSplit) -> FloatArray:
    """Per query: positives among the candidates / all positives."""
    out: FloatArray = split.q_n_pos_cand() / np.maximum(split.q_n_pos, 1)
    return out


VIEWS = ("all", "with_positive")


def view_queries(split: RankingSplit, view: str) -> npt.NDArray[np.int64]:
    """Query indices of a view: ``all`` or ``with_positive`` (>= 1 positive candidate)."""
    if view == "all":
        return np.arange(split.n_queries, dtype=np.int64)
    if view == "with_positive":
        return np.flatnonzero(split.q_n_pos_cand() > 0).astype(np.int64)
    raise ValueError(f"unknown view {view!r}")


def evaluate_split(
    split: RankingSplit,
    scores: Mapping[str, FloatArray],
    *,
    k: int,
    resamples: int,
    seed: int,
    pairs: Sequence[tuple[str, str]] = (),
    slices: bool = True,
    view: str = "all",
) -> dict[str, Any]:
    """Metrics with 95% user-bootstrap CIs (+ paired differences, + rating-band slices) over
    the queries of ``view``."""
    per_query = {
        name: per_query_metrics(split.y, np.asarray(s, np.float64), split.q_start, split.q_n_pos, k)
        for name, s in scores.items()
    }
    idx = view_queries(split, view)
    out = _summary(split, per_query, idx, pairs, resamples, seed)
    out["view"] = view
    out["share_of_split"] = len(idx) / split.n_queries if split.n_queries else float("nan")
    if slices:
        out["slices"] = {}
        for lo, hi in RATING_BANDS:
            band = idx[band_mask(split.q_rating[idx], lo, hi)]
            if len(band):
                out["slices"][band_name(lo, hi)] = _summary(
                    split, per_query, band, pairs, resamples, seed
                )
    return out


def evaluate_views(
    split: RankingSplit, scores: Mapping[str, FloatArray], **kw: Any
) -> dict[str, dict[str, Any]]:
    """``evaluate_split`` in both views."""
    return {v: evaluate_split(split, scores, view=v, **kw) for v in VIEWS}


def _summary(
    split: RankingSplit,
    per_query: Mapping[str, QueryMetrics],
    idx: npt.NDArray[np.int64],
    pairs: Sequence[tuple[str, str]],
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    users = split.q_user[idx]
    sub = {n: QueryMetrics(ndcg=m.ndcg[idx], recall=m.recall[idx]) for n, m in per_query.items()}
    out = summarize_methods(users, sub, pairs=pairs, resamples=resamples, seed=seed)
    boot = UserBootstrap(users, resamples=resamples, seed=seed)
    out["candidate_recall"] = boot.estimate(candidate_recall(split)[idx]).to_json()
    out["queries"] = len(idx)
    out["users"] = len(np.unique(users))
    return out
