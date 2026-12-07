"""Tune and evaluate the per-tag skill model on next-attempt prediction (PLAN.md §5.2, §5.5).

**Task.** At an anchor T, each user's model is fit with ``cpcoach_core.skill`` on the attempts
first submitted at or before T (solved only if solved by T) and predicts every attempt on a
rated problem first submitted in (T, T + 14 d]; the label is "solved within the window".
Problems the user had already solved by T are not targets. Anchors run every 14 days through
the split's anchor window (``splits.py``), so label windows tile the split without overlap.

**Variants** (each tuned on validation log loss only, then evaluated once on test):

* ``full``: per-tag offsets + global offset + recency weighting + context bias;
* ``no_recency``: same, h = infinity;
* ``global_only``: no per-tag offsets (isolates the per-tag lift);
* ``rating_only``: Elo on the rating alone (delta = g = 0), context bias only.

**Search.** Coordinate descent on validation log loss: context biases (per-context 1-D
logistic fits on the validation logits), then the (tau x h) grid, then tau_global, repeated
``rounds`` times. Per-user fits run in a process pool.
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from multiprocessing import get_context
from typing import Any

import numpy as np
import numpy.typing as npt

from cpcoach_core.attempts import build_attempts
from cpcoach_core.problems import ProblemCatalog
from cpcoach_core.rating_history import RatingHistory
from cpcoach_core.skill import (
    CONTEXTS,
    DAY,
    Observations,
    SkillParams,
    build_observations,
    fit_skill,
    sigmoid,
)

from ..dataset.load import UserData

logger = logging.getLogger(__name__)

VARIANTS = ("full", "no_recency", "global_only", "rating_only")

FloatArray = npt.NDArray[np.float64]


# --------------------------------------------------------------------------- per-user data
@dataclass(frozen=True)
class UserObs:
    """A user's attempts on rated problems (full history; ``as_of`` views per anchor).

    The tag matrix is dropped to keep worker memory small and rebuilt from the catalog rows.
    """

    handle: str
    t: npt.NDArray[np.int64]
    difficulty: FloatArray
    rating: FloatArray
    context: npt.NDArray[np.int8]
    row: npt.NDArray[np.int64]
    solved_at: npt.NDArray[np.int64]
    history: RatingHistory

    def observations(self, tags: npt.NDArray[np.bool_]) -> Observations:
        return Observations(
            t=self.t,
            difficulty=self.difficulty,
            rating=self.rating,
            tags=tags[self.row],
            context=self.context,
            solved=np.zeros(len(self.t), dtype=np.bool_),  # replaced by as_of()
            row=self.row,
            solved_at=self.solved_at,
        )


def prepare_users(users: Iterable[UserData], catalog: ProblemCatalog[str]) -> list[UserObs]:
    out: list[UserObs] = []
    for u in users:
        history = RatingHistory.build(u.rating_changes)
        obs = build_observations(build_attempts(u.submissions), catalog, history)
        order = np.argsort(obs.t, kind="stable")
        assert obs.row is not None and obs.solved_at is not None
        out.append(
            UserObs(
                handle=u.handle,
                t=obs.t[order],
                difficulty=obs.difficulty[order],
                rating=obs.rating[order],
                context=obs.context[order],
                row=obs.row[order],
                solved_at=obs.solved_at[order],
                history=history,
            )
        )
    return out


# --------------------------------------------------------------------------- predictions
@dataclass(frozen=True)
class Predictions:
    """One row per target attempt. ``z`` excludes the context bias (added by ``logits``)."""

    z: FloatArray
    context: npt.NDArray[np.int8]
    y: npt.NDArray[np.bool_]
    user: npt.NDArray[np.int32]
    anchor: npt.NDArray[np.int64]
    row: npt.NDArray[np.int64]
    rating_at_t: FloatArray  # NaN: user unrated at T

    def logits(self, b_ctx: Sequence[float]) -> FloatArray:
        out: FloatArray = self.z + np.asarray(b_ctx, dtype=np.float64)[self.context]
        return out

    def __len__(self) -> int:
        return len(self.z)

    @classmethod
    def concat(cls, parts: Sequence[Predictions]) -> Predictions:
        return cls(
            *(
                np.concatenate([getattr(p, f) for p in parts])
                for f in ("z", "context", "y", "user", "anchor", "row", "rating_at_t")
            )
        )


def predict_user(
    u: UserObs,
    user_index: int,
    tags: npt.NDArray[np.bool_],
    anchors: Sequence[int],
    window_s: int,
    params: SkillParams,
) -> Predictions | None:
    full = u.observations(tags)
    b = np.asarray(params.b_ctx, dtype=np.float64)
    parts: list[Predictions] = []
    for anchor in anchors:
        target = (u.t > anchor) & (u.t <= anchor + window_s)
        if not target.any():
            continue
        hist = full.as_of(anchor)
        assert hist.row is not None
        solved_before = np.isin(u.row, hist.row[hist.solved])
        target &= ~solved_before
        if not target.any():
            continue
        rating = u.history.rating_at(anchor)
        fit = fit_skill(hist, as_of=anchor, rating=rating, params=params)
        ctx = u.context[target]
        z = fit.logit(u.difficulty[target], tags[u.row[target]], ctx) - b[ctx]
        n = int(target.sum())
        parts.append(
            Predictions(
                z=z,
                context=ctx,
                y=u.solved_at[target] <= anchor + window_s,
                user=np.full(n, user_index, dtype=np.int32),
                anchor=np.full(n, anchor, dtype=np.int64),
                row=u.row[target],
                rating_at_t=np.full(n, np.nan if rating is None else rating),
            )
        )
    return Predictions.concat(parts) if parts else None


# Worker state (set once per process by the pool initializer).
_USERS: list[UserObs] = []
_TAGS: npt.NDArray[np.bool_] = np.zeros((0, 0), dtype=np.bool_)


def _init_worker(users: list[UserObs], tags: npt.NDArray[np.bool_]) -> None:
    global _USERS, _TAGS
    _USERS, _TAGS = users, tags


def _predict_chunk(
    indices: Sequence[int], anchors: Sequence[int], window_s: int, params: SkillParams
) -> Predictions | None:
    parts = [
        p
        for i in indices
        if (p := predict_user(_USERS[i], i, _TAGS, anchors, window_s, params)) is not None
    ]
    return Predictions.concat(parts) if parts else None


class Evaluator:
    """Runs the per-user fits for one parameter setting over a set of anchors."""

    def __init__(
        self,
        users: list[UserObs],
        tags: npt.NDArray[np.bool_],
        *,
        window_days: int,
        workers: int,
        chunks: int = 64,
    ) -> None:
        self.users = users
        self.tags = tags
        self.window_s = window_days * DAY
        self.workers = workers
        n = len(users)
        self._chunks = [list(range(i, n, chunks)) for i in range(min(chunks, n))]
        self._pool: ProcessPoolExecutor | None = None
        self.fits_run = 0

    def __enter__(self) -> Evaluator:
        if self.workers > 1:
            os.environ.setdefault("OMP_NUM_THREADS", "1")  # tiny matrices: no BLAS threads
            os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
            os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
            self._pool = ProcessPoolExecutor(
                self.workers,
                mp_context=get_context("spawn"),
                initializer=_init_worker,
                initargs=(self.users, self.tags),
            )
        else:
            _init_worker(self.users, self.tags)
        return self

    def __exit__(self, *exc: object) -> None:
        if self._pool is not None:
            self._pool.shutdown()

    def predict(self, anchors: Sequence[int], params: SkillParams) -> Predictions:
        if self._pool is None:
            parts = [_predict_chunk(c, anchors, self.window_s, params) for c in self._chunks]
        else:
            futures = [
                self._pool.submit(_predict_chunk, c, anchors, self.window_s, params)
                for c in self._chunks
            ]
            parts = [f.result() for f in futures]
        found = [p for p in parts if p is not None]
        if not found:
            raise ValueError("no target attempts for these anchors")
        preds = Predictions.concat(found)
        # Deterministic order regardless of chunking: by user, anchor, then original order.
        order = np.lexsort((preds.anchor, preds.user))
        return Predictions(*(getattr(preds, f)[order] for f in Predictions.__dataclass_fields__))


# --------------------------------------------------------------------------- metrics
def log_loss(y: npt.NDArray[np.bool_], logit: FloatArray) -> float:
    """Mean binary cross-entropy computed from logits (numerically stable)."""
    return float(np.mean(np.logaddexp(0.0, logit) - y * logit))


def fit_context_bias(preds: Predictions, start: Sequence[float]) -> tuple[float, ...]:
    """Per-context bias minimising log loss of sigmoid(z + b) (1-D Newton per context)."""
    out: list[float] = []
    for c in range(len(CONTEXTS)):
        m = preds.context == c
        b = float(start[c])
        if not m.any():
            out.append(b)
            continue
        z, y = preds.z[m], preds.y[m].astype(np.float64)
        for _ in range(50):
            p = sigmoid(z + b)
            g = float(np.sum(p - y))
            h = float(np.sum(p * (1 - p))) + 1e-9
            step = g / h
            b -= step
            if abs(step) < 1e-7:
                break
        out.append(round(b, 6))
    return tuple(out)


# --------------------------------------------------------------------------- tuning
@dataclass(frozen=True)
class Trial:
    params: SkillParams
    log_loss: float


@dataclass
class TuneResult:
    variant: str
    params: SkillParams
    val_log_loss: float
    trials: list[Trial]


def variant_base(variant: str, unrated_mean: float, unrated_sd: float) -> SkillParams:
    base = SkillParams(unrated_mean=unrated_mean, unrated_sd=unrated_sd)
    match variant:
        case "full":
            return base
        case "no_recency":
            return replace(base, h_days=None)
        case "global_only":
            return replace(base, use_tags=False)
        case "rating_only":
            return replace(base, use_tags=False, use_global=False, h_days=None)
    raise ValueError(f"unknown variant {variant!r}")


def tune_variant(
    variant: str,
    evaluate: Callable[[SkillParams], Predictions],
    *,
    grid_tau: Sequence[float],
    grid_h: Sequence[float | None],
    grid_tau_global: Sequence[float],
    rounds: int,
    start: SkillParams,
) -> TuneResult:
    """Coordinate descent on validation log loss (see the module docstring)."""
    trials: list[Trial] = []
    cache: dict[SkillParams, tuple[float, Predictions]] = {}

    def score(p: SkillParams) -> tuple[float, Predictions]:
        if p not in cache:
            t0 = time.perf_counter()
            preds = evaluate(p)
            ll = log_loss(preds.y, preds.logits(p.b_ctx))
            cache[p] = (ll, preds)
            trials.append(Trial(p, ll))
            logger.info(
                "trial",
                extra={
                    "variant": variant,
                    "tau": p.tau,
                    "h_days": p.h_days,
                    "tau_global": p.tau_global,
                    "b_ctx": ",".join(f"{b:.3f}" for b in p.b_ctx),
                    "val_log_loss": round(ll, 5),
                    "targets": len(preds),
                    "seconds": round(time.perf_counter() - t0, 1),
                },
            )
        return cache[p]

    def refit_bias(p: SkillParams) -> SkillParams:
        _, preds = score(p)
        b = fit_context_bias(preds, p.b_ctx)
        return replace(p, b_ctx=(b[0], b[1], b[2], b[3]))

    best = refit_bias(start)
    has_fit = start.use_tags or start.use_global
    for _ in range(rounds if has_fit else 1):
        if has_fit:
            taus = grid_tau if start.use_tags else (best.tau,)
            hs = grid_h if variant != "no_recency" else (None,)
            candidates = [replace(best, tau=t, h_days=h) for t in taus for h in hs]
            best = min(candidates, key=lambda p: score(p)[0])
            best = min(
                [replace(best, tau_global=tg) for tg in grid_tau_global],
                key=lambda p: score(p)[0],
            )
        best = refit_bias(best)
    ll, _ = score(best)
    return TuneResult(variant=variant, params=best, val_log_loss=ll, trials=trials)


# --------------------------------------------------------------------------- report numbers
def metric_summary(y: npt.NDArray[np.bool_], logit: FloatArray) -> dict[str, float]:
    from sklearn.metrics import brier_score_loss, roc_auc_score

    p = sigmoid(logit)
    return {
        "log_loss": log_loss(y, logit),
        "auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else math.nan,
        "brier": float(brier_score_loss(y, p)),
        "n": float(len(y)),
        "base_rate": float(np.mean(y)),
        "mean_pred": float(np.mean(p)),
    }


def bootstrap_users(
    users: npt.NDArray[np.int32],
    stat: Callable[[npt.NDArray[np.int64]], dict[str, float]],
    *,
    resamples: int,
    seed: int,
) -> dict[str, tuple[float, float]]:
    """95% percentile CIs of ``stat`` over resamples of *users* (rows grouped by user)."""
    order = np.argsort(users, kind="stable")
    uniq, starts, counts = np.unique(users[order], return_index=True, return_counts=True)
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {}
    for _ in range(resamples):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([order[starts[i] : starts[i] + counts[i]] for i in pick])
        for k, v in stat(idx).items():
            samples.setdefault(k, []).append(v)
    return {
        k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in samples.items()
    }


def calibration_bins(
    y: npt.NDArray[np.bool_], logit: FloatArray, bins: int = 10
) -> list[dict[str, float]]:
    """Equal-width bins of the predicted probability: mean prediction vs observed rate."""
    p = sigmoid(logit)
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    out = []
    for b in range(bins):
        m = which == b
        if m.any():
            out.append(
                {
                    "lo": float(edges[b]),
                    "hi": float(edges[b + 1]),
                    "mean_pred": float(p[m].mean()),
                    "observed": float(y[m].mean()),
                    "n": float(m.sum()),
                }
            )
    return out


def params_json(p: SkillParams) -> dict[str, Any]:
    return p.to_dict()
