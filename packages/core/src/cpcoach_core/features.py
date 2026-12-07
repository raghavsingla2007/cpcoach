"""Point-in-time ranking features for (user u, anchor T, candidate problems) (PLAN.md §5.4).

One code path serves both sides: offline T is the query anchor and the inputs come from the
snapshot; online T is "now" and the inputs come from Postgres + ``problem_stats.npz``. Every
input is a ``UserState`` built **as of T**, the catalog, and as-of-T popularity counts, so no
value can depend on data dated after T (checked by the leakage test).

The column order and dtypes are ``FEATURE_SPEC``; the export writes it to
``feature_spec.json`` and the API refuses to start if the shipped model disagrees. All columns
are float32; NaN means "not defined" (e.g. days since the last contest of a user with none)
and is handled natively by LightGBM.

Columns
-------
User (same for every candidate of a query):
    ``user_rating`` R_u (effective rating, or the skill estimate if unrated), ``user_rated``,
    ``user_max_rating_3y``, ``user_rating_slope_5`` (rating points per contest, least squares
    over the last 5 rated contests), ``user_contests_3y``, ``user_days_since_contest``,
    ``user_subs_30d``, ``user_solve_rate_30d`` (solved / attempts first submitted in the last
    30 days), ``user_theta_global``.
    Rating counts and maxima use a 3-year window: the training crawl holds rating changes
    since 2019 only, so all-time values would differ between training and serving.
Problem:
    ``prob_rating``, ``tag_<name>`` multi-hot (``problems.TAGS`` order), division one-hot
    ``div_*``, ``prob_index`` (letter position), ``prob_age_days`` (T - contest start),
    ``prob_log_popularity`` (log1p of as-of-T solves among the sampled users).
User x problem:
    ``rating_gap`` d_p - R_u; ``p_solve`` (skill model; upsolve context for upsolve candidates,
    practice otherwise); ``skill_gap_min`` / ``skill_gap_mean`` over the problem's tags of
    d_p - theta_{u,t} (d_p - theta_global for untagged problems); ``weakness`` = max over the
    problem's tags of (theta_global - theta_{u,t}) / sigma_{u,t} (0 if untagged);
    ``days_since_tag_practice`` (min over the problem's tags of days since u last attempted a
    problem with that tag, NaN if never); ``is_upsolve``; ``prior_failed_attempt``.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from .attempts import AttemptContext
from .problems import DIVISIONS, N_TAGS, TAGS, ProblemCatalog
from .skill import CONTEXT_CODE
from .user_state import UserState

FEATURE_SPEC_VERSION = 1
DAY = 86_400
RATING_WINDOW_DAYS = 3 * 365
RECENT_DAYS = 30
SLOPE_CONTESTS = 5


@dataclass(frozen=True)
class Feature:
    name: str
    dtype: str = "float32"


def _tag_column(tag: str) -> str:
    return "tag_" + tag.replace(" ", "_").replace("-", "_")


_DIV_COLUMNS = ("div_unknown", *("div_" + d.replace("+", "_") for d in DIVISIONS))

USER_FEATURES = (
    "user_rating",
    "user_rated",
    "user_max_rating_3y",
    "user_rating_slope_5",
    "user_contests_3y",
    "user_days_since_contest",
    "user_subs_30d",
    "user_solve_rate_30d",
    "user_theta_global",
)
PROBLEM_FEATURES = (
    "prob_rating",
    *(_tag_column(t) for t in TAGS),
    *_DIV_COLUMNS,
    "prob_index",
    "prob_age_days",
    "prob_log_popularity",
)
PAIR_FEATURES = (
    "rating_gap",
    "p_solve",
    "skill_gap_min",
    "skill_gap_mean",
    "weakness",
    "days_since_tag_practice",
    "is_upsolve",
    "prior_failed_attempt",
)
FEATURE_SPEC: tuple[Feature, ...] = tuple(
    Feature(n) for n in (*USER_FEATURES, *PROBLEM_FEATURES, *PAIR_FEATURES)
)
FEATURE_NAMES: tuple[str, ...] = tuple(f.name for f in FEATURE_SPEC)
FEATURE_INDEX: dict[str, int] = {n: i for i, n in enumerate(FEATURE_NAMES)}
# The ablation without skill-model features (PLAN.md §5.5).
SKILL_FEATURES = (
    "user_theta_global",
    "p_solve",
    "skill_gap_min",
    "skill_gap_mean",
    "weakness",
)


def feature_spec() -> dict[str, Any]:
    """The ``feature_spec.json`` document (ordered names and dtypes)."""
    return {
        "version": FEATURE_SPEC_VERSION,
        "features": [{"name": f.name, "dtype": f.dtype} for f in FEATURE_SPEC],
    }


def user_features[P: Hashable](state: UserState[P]) -> npt.NDArray[np.float64]:
    t = state.as_of
    h = state.history
    n_rated = h.count_at(t)
    window = (h.rated_at > t - RATING_WINDOW_DAYS * DAY) & (h.rated_at <= t)
    recent = h.effective[max(0, n_rated - SLOPE_CONTESTS) : n_rated]
    slope = np.nan
    if len(recent) >= 2:
        x = np.arange(len(recent), dtype=np.float64) - (len(recent) - 1) / 2
        slope = float(x @ (recent - recent.mean()) / (x @ x))
    since = t - RECENT_DAYS * DAY
    subs_30d = int(
        len(state.submissions_at) - np.searchsorted(state.submissions_at, since, "right")
    )
    recent_attempts = [a for a in state.attempts if a.first_submit_at > since]
    solve_rate = (
        sum(a.solved for a in recent_attempts) / len(recent_attempts) if recent_attempts else np.nan
    )
    return np.array(
        [
            state.rating,
            float(state.rated),
            float(h.effective[window].max()) if window.any() else np.nan,
            slope,
            float(window.sum()),
            (t - float(h.rated_at[n_rated - 1])) / DAY if n_rated else np.nan,
            float(subs_30d),
            solve_rate,
            state.skill.theta_global,
        ],
        dtype=np.float64,
    )


def build_features[P: Hashable](
    state: UserState[P],
    catalog: ProblemCatalog[P],
    rows: npt.NDArray[np.int64],
    popularity: npt.NDArray[np.int64],
) -> npt.NDArray[np.float32]:
    """Feature matrix (len(rows), len(FEATURE_SPEC)) for candidate ``rows`` at ``state.as_of``.

    ``popularity``: as-of-T solve counts per catalog row (``SolveTimes.counts_at(T)``).
    """
    n = len(rows)
    t = state.as_of
    skill = state.skill
    d = catalog.rating[rows]
    tags = catalog.tags[rows]
    has_tags = tags.any(axis=1)
    out = np.full((n, len(FEATURE_SPEC)), np.nan, dtype=np.float64)

    # ---- user
    out[:, : len(USER_FEATURES)] = user_features(state)[None, :]

    # ---- problem
    col = len(USER_FEATURES)
    out[:, col] = d
    out[:, col + 1 : col + 1 + N_TAGS] = tags
    col += 1 + N_TAGS
    div = np.zeros((n, len(_DIV_COLUMNS)))
    div[np.arange(n), catalog.division[rows].astype(np.intp)] = 1.0
    out[:, col : col + len(_DIV_COLUMNS)] = div
    col += len(_DIV_COLUMNS)
    out[:, col] = catalog.index_ordinal[rows]
    out[:, col + 1] = (t - catalog.contest_start[rows]) / DAY
    out[:, col + 2] = np.log1p(popularity[rows].astype(np.float64))

    # ---- user x problem
    is_upsolve = state.upsolve[rows]
    ctx = np.where(
        is_upsolve, CONTEXT_CODE[AttemptContext.UPSOLVE], CONTEXT_CODE[AttemptContext.PRACTICE]
    ).astype(np.int8)
    gaps = np.where(tags, d[:, None] - skill.theta[None, :], np.nan)
    deficit_z = np.where(tags, ((skill.theta_global - skill.theta) / skill.sigma)[None, :], np.nan)
    last_tag = _last_tag_practice(state, catalog)  # (N_TAGS,) Unix seconds or NaN
    tag_days = np.where(tags, ((t - last_tag) / DAY)[None, :], np.nan)

    pair = {
        "rating_gap": d - state.rating,
        "p_solve": skill.p_solve(d, tags, ctx),
        "skill_gap_min": _row_reduce(np.nanmin, gaps, has_tags, d - skill.theta_global),
        "skill_gap_mean": _row_reduce(np.nanmean, gaps, has_tags, d - skill.theta_global),
        "weakness": _row_reduce(np.nanmax, deficit_z, has_tags, np.zeros(n)),
        "days_since_tag_practice": _row_reduce(
            np.nanmin, tag_days, has_tags & ~np.isnan(tag_days).all(axis=1), np.full(n, np.nan)
        ),
        "is_upsolve": is_upsolve.astype(np.float64),
        "prior_failed_attempt": state.failed[rows].astype(np.float64),
    }
    for name, values in pair.items():
        out[:, FEATURE_INDEX[name]] = values
    return out.astype(np.float32)


def _row_reduce(
    fn: Any,
    values: npt.NDArray[np.float64],
    mask: npt.NDArray[np.bool_],
    fallback: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    out = fallback.astype(np.float64).copy()
    if mask.any():
        out[mask] = fn(values[mask], axis=1)
    return out


def _last_tag_practice[P: Hashable](
    state: UserState[P], catalog: ProblemCatalog[P]
) -> npt.NDArray[np.float64]:
    """Per tag: the latest first submission of an attempt (any context) on a problem with that
    tag, as of T (NaN if never)."""
    rows = catalog.rows_of(a.problem for a in state.attempts)
    known = rows >= 0
    last = np.full(N_TAGS, np.nan)
    if not known.any():
        return last
    times = np.array([a.first_submit_at for a in state.attempts], dtype=np.float64)[known]
    tag_hits = catalog.tags[rows[known]]
    per_tag = np.where(tag_hits, times[:, None], -np.inf).max(axis=0)
    last[np.isfinite(per_tag)] = per_tag[np.isfinite(per_tag)]
    return last
