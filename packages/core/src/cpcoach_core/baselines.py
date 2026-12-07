"""Ranking baselines (PLAN.md §5.5), evaluated on the same queries and candidates as the ranker.

* **B1 popularity**: as-of-T solve count among the sampled users (``core.popularity``).
* **B2 heuristic**: weak-tag weight x Gaussian(d_p - (R_u + 100), sigma = 150). B2 is also the
  production cold-start / gate-failed fallback.
* **B3 contest recency**: ``(1 + as-of-T solves) / max(1, days since the contest started)``,
  the same score as the ``trending`` candidate prefilter (``core.candidates``). Added as an
  evaluation baseline after validation showed that practice concentrates on recent rounds,
  which B1 and B2 ignore; it is not a serving strategy.

The **weak-tag weight** of a problem is ``1 + max(0, max_t deficit_t) / 100`` with
``deficit_t = theta_global - theta_t`` over the problem's tags: a tag 200 points below the
user's global skill triples the weight. Shrinkage (``core.skill``) keeps rarely attempted
tags near ``theta_global``, so only well-evidenced weaknesses count. Problems without tags
get weight 1.
"""

from __future__ import annotations

from collections.abc import Hashable

import numpy as np
import numpy.typing as npt

from .problems import ProblemCatalog
from .user_state import UserState

B2_TARGET_OFFSET = 100.0  # aim slightly above R_u
B2_SIGMA = 150.0
DAY = 86_400
WEAK_TAG_SCALE = 100.0  # rating points of deficit per +1 weight

FloatArray = npt.NDArray[np.float64]


def tag_deficits[P: Hashable](
    state: UserState[P], catalog: ProblemCatalog[P], rows: npt.NDArray[np.int64]
) -> FloatArray:
    """(len(rows), N_TAGS) matrix of ``theta_global - theta_t``, NaN where the problem lacks
    the tag."""
    deficit = state.skill.theta_global - state.skill.theta  # (N_TAGS,)
    tags = catalog.tags[rows]
    out: FloatArray = np.where(tags, deficit[None, :], np.nan)
    return out


def weak_tag_weight[P: Hashable](
    state: UserState[P], catalog: ProblemCatalog[P], rows: npt.NDArray[np.int64]
) -> FloatArray:
    d = tag_deficits(state, catalog, rows)
    has = ~np.isnan(d).all(axis=1)
    worst = np.zeros(len(rows))
    worst[has] = np.nanmax(d[has], axis=1)
    out: FloatArray = 1.0 + np.maximum(worst, 0.0) / WEAK_TAG_SCALE
    return out


def b1_popularity(counts: npt.NDArray[np.int64], rows: npt.NDArray[np.int64]) -> FloatArray:
    """B1 score: as-of-T solve count (``SolveTimes.counts_at(T)``)."""
    out: FloatArray = counts[rows].astype(np.float64)
    return out


def b3_recency[P: Hashable](
    catalog: ProblemCatalog[P],
    counts: npt.NDArray[np.int64],
    rows: npt.NDArray[np.int64],
    as_of: int,
) -> FloatArray:
    """B3 score: (1 + as-of-T solves) / max(1, days since the contest started).

    ``rows`` must be problems whose contest had started by ``as_of`` (eligible candidates).
    """
    age_days = (as_of - catalog.contest_start[rows]) / DAY
    out: FloatArray = (1.0 + counts[rows].astype(np.float64)) / np.maximum(age_days, 1.0)
    return out


def b2_heuristic[P: Hashable](
    state: UserState[P], catalog: ProblemCatalog[P], rows: npt.NDArray[np.int64]
) -> FloatArray:
    """B2 score: weak-tag weight x Gaussian(d_p - (R_u + 100), sigma = 150)."""
    gap = catalog.rating[rows] - (state.rating + B2_TARGET_OFFSET)
    closeness = np.exp(-0.5 * (gap / B2_SIGMA) ** 2)
    out: FloatArray = weak_tag_weight(state, catalog, rows) * np.nan_to_num(closeness)
    return out
