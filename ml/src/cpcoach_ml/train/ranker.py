"""LightGBM lambdarank on the ranking queries (PLAN.md §5.5, roadmap task 26).

* Grouped by query, float32 features in ``FEATURE_SPEC`` order, graded labels 0-3 with
  LightGBM's default label gain (2^grade - 1, the same gain as the reported NDCG).
* A small grid (``ranking.lightgbm.grid``) is tuned on **validation only**: each grid point
  trains on train with early stopping on validation NDCG@10; the point with the best
  validation NDCG@10 (``ranking_metrics``: over every validation query, ties averaged) wins.
* Queries whose candidates hold no positive give no gradient; they are left out of the
  LightGBM datasets (LightGBM would score them NDCG = 1 on validation, a constant) but stay in
  every reported metric.
* The ablation without the skill-model features (``core.features.SKILL_FEATURES``) reuses the
  selected hyperparameters with its own early stopping.
* The final model is the train-only model at the selected grid point, saved with its best
  iteration count; nothing is refit on validation, and **test is never read here**.

Outputs (``<models_dir>/<snapshot>/``, gitignored): ``ranker.txt``, ``ranker_no_skill.txt``,
``train_summary.json`` (grid results, timings, validation metrics with CIs, sha256s).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt

from cpcoach_core.features import FEATURE_NAMES, SKILL_FEATURES

from ..evaluate.ranking import baseline_scores, evaluate_views
from ..evaluate.ranking_metrics import per_query_metrics
from .config import RankingConfig
from .queries import RankingSplit, load_meta, load_split

logger = logging.getLogger(__name__)

RANKER_FILE = "ranker.txt"
ABLATION_FILE = "ranker_no_skill.txt"
SUMMARY_FILE = "train_summary.json"
FULL = "LTR"
ABLATION = "LTR-no-skill"
RANDOM = "Random"  # validation-only reference

FloatArray = npt.NDArray[np.float64]


def feature_sets() -> dict[str, list[str]]:
    return {
        FULL: list(FEATURE_NAMES),
        ABLATION: [f for f in FEATURE_NAMES if f not in SKILL_FEATURES],
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def grid_points(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = sorted(grid)
    return [
        dict(zip(keys, values, strict=True))
        for values in itertools.product(*(grid[k] for k in keys))
    ]


def base_params(cfg: RankingConfig) -> dict[str, Any]:
    params: dict[str, Any] = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "eval_at": [cfg.k],
        "seed": cfg.seed,
        "deterministic": True,
        "force_row_wise": True,
        "feature_pre_filter": False,  # min_data_in_leaf varies over the grid
        "verbosity": -1,
    }
    params.update(cfg.lgbm.fixed)
    return params


def _with_positive(split: RankingSplit) -> RankingSplit:
    return split.subset(np.flatnonzero(split.q_n_pos_cand() > 0))


def lgb_dataset(
    split: RankingSplit,
    columns: list[int],
    *,
    reference: lgb.Dataset | None = None,
) -> lgb.Dataset:
    s = _with_positive(split)
    x = s.X if len(columns) == s.X.shape[1] else np.ascontiguousarray(s.X[:, columns])
    return lgb.Dataset(
        x,
        label=s.y.astype(np.float32),
        group=s.group_sizes,
        feature_name=[FEATURE_NAMES[c] for c in columns],
        reference=reference,
        params={"feature_pre_filter": False, "verbosity": -1},
        free_raw_data=True,
    )


def predict(booster: lgb.Booster, split: RankingSplit, columns: list[int]) -> FloatArray:
    x = split.X if len(columns) == split.X.shape[1] else split.X[:, columns]
    out: FloatArray = np.asarray(booster.predict(x, num_threads=0), dtype=np.float64)
    return out


@dataclass
class GridResult:
    params: dict[str, Any]
    best_iteration: int
    val_ndcg: float
    val_recall: float
    seconds: float


def _fit(
    params: dict[str, Any],
    dtrain: lgb.Dataset,
    dval: lgb.Dataset,
    cfg: RankingConfig,
) -> lgb.Booster:
    return lgb.train(
        params,
        dtrain,
        num_boost_round=cfg.lgbm.num_boost_round,
        valid_sets=[dval],
        valid_names=["validation"],
        callbacks=[
            lgb.early_stopping(
                cfg.lgbm.early_stopping_rounds, first_metric_only=True, verbose=False
            )
        ],
    )


def _val_metrics(
    booster: lgb.Booster, val: RankingSplit, columns: list[int], k: int
) -> tuple[float, float]:
    m = per_query_metrics(val.y, predict(booster, val, columns), val.q_start, val.q_n_pos, k)
    return float(m.ndcg.mean()), float(m.recall.mean())


def train_rankers(data_dir: Path, out_dir: Path, cfg: RankingConfig) -> dict[str, Any]:
    """Grid on validation, final + ablation models, ``train_summary.json``. Never reads test."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = load_meta(data_dir)
    if meta["feature_names"] != list(FEATURE_NAMES):
        raise ValueError("ranking dataset was built with a different feature spec; rebuild it")
    t_all = time.perf_counter()
    val = load_split(data_dir, "validation")
    train = load_split(data_dir, "train")
    sets = feature_sets()
    cols = {name: [FEATURE_NAMES.index(f) for f in feats] for name, feats in sets.items()}
    params0 = base_params(cfg)

    # ---- grid (full features), validation only
    dtrain = lgb_dataset(train, cols[FULL])
    dval = lgb_dataset(val, cols[FULL], reference=dtrain)
    grid: list[GridResult] = []
    best_booster: lgb.Booster | None = None
    best_ndcg = -np.inf
    for point in grid_points(cfg.lgbm.grid) or [{}]:
        t0 = time.perf_counter()
        booster = _fit({**params0, **point}, dtrain, dval, cfg)
        ndcg, recall = _val_metrics(booster, val, cols[FULL], cfg.k)
        r = GridResult(point, int(booster.best_iteration), ndcg, recall, time.perf_counter() - t0)
        grid.append(r)
        logger.info(
            "grid point",
            extra={
                **point,
                "best_iteration": r.best_iteration,
                "val_ndcg": round(ndcg, 5),
                "val_recall": round(recall, 5),
                "seconds": round(r.seconds, 1),
            },
        )
        if ndcg > best_ndcg:  # strict: the first of equal grid points wins
            best_booster, best_ndcg = booster, ndcg
    assert best_booster is not None
    best = max(grid, key=lambda g: g.val_ndcg)  # max() keeps the first of equals too
    ranker_path = out_dir / RANKER_FILE
    best_booster.save_model(str(ranker_path), num_iteration=best.best_iteration)
    importance = dict(
        zip(
            best_booster.feature_name(),
            (
                float(x)
                for x in best_booster.feature_importance("gain", iteration=best.best_iteration)
            ),
            strict=True,
        )
    )
    del dtrain, dval

    # ---- ablation: selected hyperparameters, own early stopping
    t0 = time.perf_counter()
    dtrain_a = lgb_dataset(train, cols[ABLATION])
    dval_a = lgb_dataset(val, cols[ABLATION], reference=dtrain_a)
    del train
    ablation = _fit({**params0, **best.params}, dtrain_a, dval_a, cfg)
    ablation_seconds = time.perf_counter() - t0
    ablation_path = out_dir / ABLATION_FILE
    ablation.save_model(str(ablation_path), num_iteration=ablation.best_iteration)
    del dtrain_a, dval_a

    # ---- validation metrics of every method (with CIs), from the saved files
    full_model = lgb.Booster(model_file=str(ranker_path))
    abl_model = lgb.Booster(model_file=str(ablation_path))
    scores = {
        RANDOM: np.zeros(len(val.y)),  # all tied: the expected score of a random order
        **baseline_scores(val),
        FULL: predict(full_model, val, cols[FULL]),
        ABLATION: predict(abl_model, val, cols[ABLATION]),
    }
    val_eval = evaluate_views(
        val,
        scores,
        k=cfg.k,
        resamples=cfg.bootstrap_resamples,
        seed=cfg.seed,
        pairs=[(FULL, "B3"), (FULL, "B2"), (FULL, "B1"), (FULL, ABLATION), ("B3", "B2")],
    )
    summary: dict[str, Any] = {
        "format": 1,
        "snapshot": meta["snapshot"],
        "data_dir": str(data_dir),
        "params": {**params0, **best.params},
        "grid": [
            {
                "params": g.params,
                "best_iteration": g.best_iteration,
                "val_ndcg": g.val_ndcg,
                "val_recall": g.val_recall,
                "seconds": round(g.seconds, 1),
            }
            for g in grid
        ],
        "selected": {
            "params": best.params,
            "best_iteration": best.best_iteration,
            "val_ndcg": best.val_ndcg,
        },
        "ablation": {
            "features_removed": list(SKILL_FEATURES),
            "best_iteration": int(ablation.best_iteration),
            "seconds": round(ablation_seconds, 1),
        },
        "feature_names": sets,
        "feature_importance_gain": importance,
        "validation": val_eval,
        "files": {
            RANKER_FILE: sha256_file(ranker_path),
            ABLATION_FILE: sha256_file(ablation_path),
        },
        "train_seconds": {
            "grid_total": round(sum(g.seconds for g in grid), 1),
            "selected_model": round(best.seconds, 1),
            "all": round(time.perf_counter() - t_all, 1),
        },
        "lightgbm_version": lgb.__version__,
    }
    (out_dir / SUMMARY_FILE).write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
    return summary
