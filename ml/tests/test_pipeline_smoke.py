"""Synthetic end-to-end pipeline smoke test (PLAN.md §8): raw crawl fixtures -> snapshot ->
ranking queries -> LightGBM training (validation only) -> single test evaluation -> gated
export, in well under 60 s. Also checks both gate branches of the export and that the bundle
loads with numpy + lightgbm only.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from cpcoach_core.bundle import (
    FEATURE_SPEC_FILE,
    METADATA_FILE,
    PROBLEM_STATS_FILE,
    RANKER_FILE,
    SKILL_FILE,
    load_bundle,
)
from cpcoach_core.skill import SkillParams
from cpcoach_ml.dataset import build_snapshot
from cpcoach_ml.dataset.load import read_manifest
from cpcoach_ml.dataset.synthetic import synthetic_raw_crawl
from cpcoach_ml.evaluate.ranking_report import (
    RESULTS_FILE,
    EvalError,
    rerender,
    run_eval,
    summary_fields,
)
from cpcoach_ml.export.bundle import export_bundle
from cpcoach_ml.splits import make_splits
from cpcoach_ml.train.config import LgbmConfig, RankingConfig
from cpcoach_ml.train.queries import build_ranking_dataset
from cpcoach_ml.train.ranker import train_rankers

PROTOCOL = "<!-- protocol:start -->\nsmoke-test protocol\n<!-- protocol:end -->\n"
FORBIDDEN = ("pandas", "polars", "pyarrow", "duckdb")


def test_pipeline_end_to_end(tmp_path: Path) -> None:
    t0 = time.perf_counter()
    raw = synthetic_raw_crawl(tmp_path / "raw", n_users=30, seed=3)
    snap = build_snapshot(raw, tmp_path / "snapshots").path
    manifest = read_manifest(snap)
    splits = make_splits(int(manifest["crawl_date_ts"]))

    params = SkillParams(tau=300.0, h_days=90.0, b_ctx=(0.75, 2.98, 0.44, 2.9), tau_global=500.0)
    skill_path = tmp_path / "skill_params.json"
    skill_path.write_text(json.dumps({"params": params.to_dict(), "test": {"auc": 0.7}}))
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "eval.md").write_text(PROTOCOL)
    cfg = RankingConfig(
        label_window_days=14,
        min_prior_submissions=30,
        max_train_queries=400,
        seed=7,
        workers=1,
        skill_params=skill_path,
        data_dir=tmp_path / "ranking",
        models_dir=tmp_path / "models",
        reports_dir=reports,
        k=10,
        bootstrap_resamples=100,
        lgbm=LgbmConfig(
            fixed={"num_threads": 2, "min_data_in_leaf": 20},
            grid={"num_leaves": [7, 15]},
            num_boost_round=60,
            early_stopping_rounds=15,
        ),
    )

    data = build_ranking_dataset(snap, cfg, splits).out_dir
    data_summary = json.loads((data / "meta.json").read_text())["splits_summary"]
    assert all(data_summary[s]["queries"] > 0 for s in ("train", "validation", "test"))
    models = cfg.models_dir / snap.name
    trained = train_rankers(data, models, cfg)
    assert len(trained["grid"]) == 2
    assert {"B1", "B2", "B3", "LTR", "LTR-no-skill", "Random"} <= set(
        trained["validation"]["all"]["methods"]
    )

    results = run_eval(data, models, cfg)
    assert PROTOCOL.strip() in (reports / "eval.md").read_text()
    assert (reports / "figures" / "eval_ndcg_by_band.png").stat().st_size > 0
    for view in ("all", "with_positive"):
        assert "LTR-B3" in results["test"][view]["differences"]
    assert summary_fields(results)["gate_passed"] is results["gate"]["passed"]  # CLI log line
    before = (reports / "eval.md").read_text()
    rerender(reports)  # figures/report from the saved results only
    assert (reports / "eval.md").read_text() == before
    with pytest.raises(EvalError):  # test is evaluated once
        run_eval(data, models, cfg)

    out = tmp_path / "bundle"
    exported = export_bundle(
        snap,
        data_dir=data,
        models_dir=models,
        reports_dir=reports,
        skill_params_path=skill_path,
        out_dir=out,
    )
    passed = results["gate"]["passed"]
    assert exported["metadata"]["gate_passed"] is passed
    assert (out / RANKER_FILE).exists() is passed
    for name in (SKILL_FILE, FEATURE_SPEC_FILE, PROBLEM_STATS_FILE, METADATA_FILE):
        assert (out / name).is_file()
    bundle = load_bundle(out)
    assert bundle.use_ranker is passed
    assert bundle.skill == params
    assert bundle.problem_stats.solves.sum() > 0
    assert exported["total_bytes"] < 5_000_000
    elapsed = time.perf_counter() - t0
    assert elapsed < 60, f"pipeline smoke test took {elapsed:.0f} s"

    # ---- both gate branches: flip the stored result (flag and numbers together)
    res_path = reports / RESULTS_FILE
    for want in (True, False, True):
        doc = json.loads(res_path.read_text())
        d = doc["test"]["all"]["differences"]["LTR-B2"]["ndcg"]
        d["lo"] = 0.01 if want else -0.01
        doc["gate"]["passed"] = want
        res_path.write_text(json.dumps(doc))
        meta = export_bundle(
            snap,
            data_dir=data,
            models_dir=models,
            reports_dir=reports,
            skill_params_path=skill_path,
            out_dir=out,
        )["metadata"]
        assert meta["gate_passed"] is want
        assert (out / RANKER_FILE).exists() is want  # stale ranker removed on failure
        assert load_bundle(out).use_ranker is want

    # A flag that disagrees with its own numbers is refused.
    doc = json.loads(res_path.read_text())
    doc["gate"]["passed"] = False
    res_path.write_text(json.dumps(doc))
    with pytest.raises(RuntimeError, match="disagrees"):
        export_bundle(
            snap,
            data_dir=data,
            models_dir=models,
            reports_dir=reports,
            skill_params_path=skill_path,
            out_dir=out,
        )

    # ---- the bundle loads with numpy + lightgbm only (fresh interpreter)
    code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "import numpy as np, lightgbm as lgb\n"
        "from cpcoach_core.bundle import load_bundle\n"
        "from cpcoach_core.features import FEATURE_NAMES\n"
        f"b = load_bundle(Path({str(out)!r}))\n"
        "assert b.use_ranker\n"
        "m = lgb.Booster(model_file=str(b.ranker_path))\n"
        "assert m.feature_name() == list(FEATURE_NAMES)\n"
        "m.predict(np.zeros((3, len(FEATURE_NAMES)), dtype=np.float32))\n"
        f"print(json.dumps(sorted(x for x in {FORBIDDEN!r} if x in sys.modules)))\n"
    )
    run = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd="/"
    )
    assert json.loads(run.stdout.strip().splitlines()[-1]) == []
