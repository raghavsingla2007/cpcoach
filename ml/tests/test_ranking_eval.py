"""Baseline evaluation on ranking queries (task 25): same candidates, slices, CIs, no test."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from cpcoach_core.skill import SkillParams
from cpcoach_ml.cli import app
from cpcoach_ml.dataset.synthetic import C, synthetic, write_snapshot
from cpcoach_ml.evaluate.ranking import (
    band_mask,
    baseline_scores,
    candidate_recall,
    evaluate_split,
)
from cpcoach_ml.evaluate.ranking_metrics import ndcg_at_k
from cpcoach_ml.splits import make_splits
from cpcoach_ml.train.config import RankingConfig
from cpcoach_ml.train.queries import build_ranking_dataset, load_split

PARAMS = SkillParams(tau=300.0, h_days=90.0, b_ctx=(0.75, 2.98, 0.44, 2.9), tau_global=500.0)


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("rank-eval")
    snap = write_snapshot(tmp / "snap", synthetic(n_users=10, seed=2))
    cfg = RankingConfig(
        label_window_days=14,
        min_prior_submissions=30,
        max_train_queries=50,
        seed=1,
        workers=1,
        skill_params=tmp / "unused.json",
        data_dir=tmp / "ranking",
        models_dir=tmp / "models",
        reports_dir=tmp / "reports",
        k=10,
        bootstrap_resamples=100,
    )
    return build_ranking_dataset(snap, cfg, make_splits(C), params=PARAMS).out_dir


def test_baselines_on_same_candidates(data_dir: Path) -> None:
    s = load_split(data_dir, "validation")
    scores = baseline_scores(s)
    assert set(scores) == {"B1", "B2", "B3"}
    assert all(len(v) == len(s.y) for v in scores.values())
    out = evaluate_split(s, scores, k=10, resamples=100, seed=0, pairs=[("B2", "B1")])
    for m in ("B1", "B2"):
        e = out["methods"][m]["ndcg"]
        assert 0.0 <= e["lo"] <= e["mean"] <= e["hi"] <= 1.0
    q = 0
    a, b = s.q_start[q], s.q_start[q + 1]
    first = ndcg_at_k(s.y[a:b], s.b2[a:b], 10)
    assert out["queries"] == s.n_queries and 0 <= first <= 1
    d = out["differences"]["B2-B1"]["ndcg"]
    assert d["mean"] == pytest.approx(
        out["methods"]["B2"]["ndcg"]["mean"] - out["methods"]["B1"]["ndcg"]["mean"]
    )
    # Slices partition the queries by R_u at T.
    assert sum(sl["queries"] for sl in out["slices"].values()) == s.n_queries
    cr = candidate_recall(s)
    assert np.all((cr >= 0) & (cr <= 1))
    assert out["candidate_recall"]["mean"] == pytest.approx(cr.mean())


def test_band_mask_edges() -> None:
    r = np.array([1199.0, 1200.0, 2399.0, 2400.0])
    assert band_mask(r, None, 1200).tolist() == [True, False, False, False]
    assert band_mask(r, 1200, 2400).tolist() == [False, True, True, False]
    assert band_mask(r, 2400, None).tolist() == [False, False, False, True]


def test_cli_refuses_test_split(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["rank-baselines", "--split", "test"])
    assert result.exit_code == 2
