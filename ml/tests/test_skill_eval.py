"""Skill-model tuning/evaluation (task 20) on small synthetic data (never the real snapshot)."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from cpcoach_core.attempts import SubmissionRecord
from cpcoach_core.problems import ProblemCatalog, ProblemRecord
from cpcoach_core.rating_history import RatingChangeRecord
from cpcoach_core.skill import CONTEXTS, SkillParams, sigmoid
from cpcoach_ml.cli import app
from cpcoach_ml.dataset.load import UserData, iter_users, load_catalog
from cpcoach_ml.dataset.synthetic import DAY, C, synthetic, write_snapshot
from cpcoach_ml.evaluate.skill import (
    Evaluator,
    Predictions,
    bootstrap_users,
    calibration_bins,
    fit_context_bias,
    log_loss,
    predict_user,
    prepare_users,
    tune_variant,
)
from cpcoach_ml.splits import make_splits


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_snapshot(tmp_path_factory.mktemp("snap") / "v1", synthetic())


# --------------------------------------------------------------------------- unit
def test_loader_builds_core_records(snapshot: Path) -> None:
    catalog = load_catalog(snapshot)
    assert len(catalog) == 600 and catalog.keys[:6] == ("1A", "1B", "1C", "1D", "1E", "2A")
    assert catalog.division[0] == 2  # "(Div. 2)"
    users = list(iter_users(snapshot))
    assert [u.handle for u in users] == sorted(u.handle for u in users)
    assert all(u.submissions and u.rating_changes for u in users)
    only = list(iter_users(snapshot, ["user03", "nobody"]))
    assert [u.handle for u in only] == ["nobody", "user03"]
    assert only[0].submissions == [] and only[0].rating_changes == []


def _toy() -> tuple[ProblemCatalog[str], UserData]:
    catalog = ProblemCatalog.build(
        [ProblemRecord(f"{i}A", i, "A", 1000 + 100 * i, ["dp"], None, None) for i in range(6)]
    )
    T = C - 100 * DAY

    def sub(sid: int, key: str, t: int, verdict: str) -> SubmissionRecord[str]:
        return SubmissionRecord(sid, key, int(key[0]), t, "PRACTICE", verdict)

    subs = [
        sub(1, "0A", T - 10 * DAY, "OK"),  # solved before T
        sub(2, "0A", T + 2 * DAY, "OK"),  # re-attempt of a solved problem: not a target
        sub(3, "1A", T - 5 * DAY, "WRONG_ANSWER"),
        sub(4, "1A", T + DAY, "OK"),  # same attempt; first submitted before T: not a target
        sub(5, "2A", T + 3 * DAY, "WRONG_ANSWER"),
        sub(6, "2A", T + 20 * DAY, "OK"),  # solved after the window: label 0
        sub(7, "3A", T + 4 * DAY, "OK"),  # label 1
        sub(8, "4A", T + 15 * DAY, "OK"),  # outside the window: not a target
    ]
    return catalog, UserData("toy", subs, [RatingChangeRecord(1, T - 50 * DAY, 1500, 1600)])


def test_targets_and_labels_follow_the_protocol() -> None:
    catalog, user = _toy()
    T = C - 100 * DAY
    [u] = prepare_users([user], catalog)
    preds = predict_user(u, 0, catalog.tags, [T], 14 * DAY, SkillParams())
    assert preds is not None
    assert [catalog.keys[r] for r in preds.row] == ["2A", "3A"]
    assert preds.y.tolist() == [False, True]
    assert preds.rating_at_t.tolist() == [1600, 1600]
    assert predict_user(u, 0, catalog.tags, [C], 14 * DAY, SkillParams()) is None


def test_predictions_do_not_depend_on_data_after_the_label_window() -> None:
    catalog, user = _toy()
    T = C - 100 * DAY
    later = [
        *user.submissions,
        SubmissionRecord(99, "5A", 5, T + 30 * DAY, "PRACTICE", "OK"),
        SubmissionRecord(100, "2A", 2, T + 31 * DAY, "PRACTICE", "OK"),
    ]
    more = replace(
        user,
        submissions=later,
        rating_changes=[*user.rating_changes, RatingChangeRecord(2, T + 20 * DAY, 1600, 2000)],
    )
    a = predict_user(
        prepare_users([user], catalog)[0], 0, catalog.tags, [T], 14 * DAY, SkillParams()
    )
    b = predict_user(
        prepare_users([more], catalog)[0], 0, catalog.tags, [T], 14 * DAY, SkillParams()
    )
    assert a is not None and b is not None
    assert np.array_equal(a.z, b.z) and np.array_equal(a.y, b.y)


def test_fit_context_bias_recovers_biases() -> None:
    rng = np.random.default_rng(0)
    n = 40_000
    z = rng.normal(0, 1.5, n)
    ctx = rng.integers(0, 4, n).astype(np.int8)
    true_b = np.array([0.3, 1.2, -0.4, 0.8])
    y = rng.random(n) < sigmoid(z + true_b[ctx])
    preds = Predictions(
        z, ctx, y, np.zeros(n, np.int32), np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n)
    )
    b = fit_context_bias(preds, (0.0, 0.0, 0.0, 0.0))
    assert np.allclose(b, true_b, atol=0.08)
    assert log_loss(y, preds.logits(b)) < log_loss(y, preds.logits((0, 0, 0, 0)))


def test_log_loss_matches_sklearn() -> None:
    from sklearn.metrics import log_loss as sk_log_loss

    rng = np.random.default_rng(1)
    logit = rng.normal(0, 2, 500)
    y = rng.random(500) < 0.6
    assert log_loss(y, logit) == pytest.approx(sk_log_loss(y, sigmoid(logit)))


def test_bootstrap_and_calibration_helpers() -> None:
    rng = np.random.default_rng(2)
    users = np.repeat(np.arange(50, dtype=np.int32), 20)
    x = rng.normal(0, 1, len(users))
    cis = bootstrap_users(users, lambda idx: {"mean": float(x[idx].mean())}, resamples=200, seed=3)
    lo, hi = cis["mean"]
    assert lo < float(x.mean()) < hi
    again = bootstrap_users(
        users, lambda idx: {"mean": float(x[idx].mean())}, resamples=200, seed=3
    )
    assert again == cis  # deterministic
    bins = calibration_bins(rng.random(1000) < 0.5, np.zeros(1000))
    assert len(bins) == 1 and bins[0]["mean_pred"] == pytest.approx(0.5)


def test_tuning_prefers_tags_when_tags_matter(snapshot: Path) -> None:
    catalog = load_catalog(snapshot)
    users = prepare_users(iter_users(snapshot), catalog)
    anchors = make_splits(C).validation.anchors(14)
    with Evaluator(users, catalog.tags, window_days=14, workers=1) as ev:
        res = tune_variant(
            "full",
            lambda p: ev.predict(anchors, p),
            grid_tau=(1.0, 250.0),
            grid_h=(None,),
            grid_tau_global=(200.0,),
            rounds=1,
            start=SkillParams(),
        )
        p1 = ev.predict(anchors, res.params)
        p2 = ev.predict(anchors, res.params)
    assert res.params.tau == 250.0  # dp offsets are real in the simulation
    assert np.array_equal(p1.z, p2.z)  # deterministic
    assert len({(t.params.tau, t.params.b_ctx) for t in res.trials}) == len(res.trials)


# --------------------------------------------------------------------------- end to end
def test_skill_eval_cli_end_to_end(snapshot: Path, tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    root = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    cfg: dict[str, Any] = __import__("yaml").safe_load(root.read_text())
    cfg["skill"] |= {
        "workers": 1,
        "bootstrap_resamples": 30,
        "rounds": 1,
        "reports_dir": str(tmp_path / "r"),
        "grid": {"tau": [100], "h_days": [180, None], "tau_global": [200]},
    }
    config.write_text(__import__("yaml").safe_dump(cfg))
    result = CliRunner().invoke(
        app, ["skill-eval", "--snapshot", str(snapshot), "--config", str(config)]
    )
    assert result.exit_code == 0, result.output
    out = tmp_path / "r"
    doc = json.loads((out / "skill_params.json").read_text())
    params = SkillParams.from_dict(doc["params"])
    assert params.tau == 100 and set(doc["params"]["b_ctx"]) == {c.value for c in CONTEXTS}
    assert set(doc["variants"]) == {"full", "no_recency", "global_only", "rating_only"}
    assert doc["variants"]["no_recency"]["params"]["h_days"] is None
    assert not doc["variants"]["rating_only"]["params"]["use_tags"]
    assert doc["splits"]["test"]["end"].startswith("2026-11-22")
    assert math.isfinite(doc["test"]["log_loss"]) and 0.5 < doc["test"]["auc"] <= 1
    report = (out / "skill.md").read_text()
    for needle in ("Headline", "Rating-only Elo", "Per-tag lift", "Calibration", "Caveats"):
        assert needle in report
    assert (out / "figures" / "skill_calibration.png").stat().st_size > 1000
    assert (out / "figures" / "skill_tag_lift.png").stat().st_size > 1000
