"""``make export-model``: write the gated model bundle to ``apps/api/models/`` (PLAN.md §5.5, §5.7).

Always writes ``skill.json``, ``feature_spec.json``, ``problem_stats.npz`` and ``metadata.json``.
Writes ``ranker.txt`` **only if the gate passes** (paired 95% CI lower bound of LTR - B2
NDCG@10 > 0 on test, from ``ml/reports/eval_results.json``); otherwise any stale
``ranker.txt`` is removed and ``metadata.json`` records ``gate_passed: false``.

The gate is recomputed from the stored numbers (never trusted from a flag), the ranker's sha256
must be the one that was evaluated, and its feature names must equal ``FEATURE_SPEC``. After
writing, the bundle is re-loaded with ``cpcoach_core.bundle`` (numpy + json) and, if present,
the ranker with ``lightgbm.Booster`` only. File sha256s and the total size are logged.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from cpcoach_core.bundle import (
    BUNDLE_FORMAT,
    FEATURE_SPEC_FILE,
    METADATA_FILE,
    PROBLEM_STATS_FILE,
    RANKER_FILE,
    SKILL_FILE,
    ProblemStats,
    load_bundle,
    sha256_file,
)
from cpcoach_core.features import FEATURE_NAMES, FEATURE_SPEC_VERSION, feature_spec
from cpcoach_core.popularity import SolveTimes
from cpcoach_core.skill import SkillParams

from ..dataset.load import load_catalog, read_manifest
from ..evaluate.ranking_report import GATE_PAIR, GATE_VIEW, HEADLINE_PAIR, RESULTS_FILE
from ..train import ranker as ranker_mod

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUT = REPO_ROOT / "apps" / "api" / "models"
REPORTED_METHODS = ("B1", "B2", "B3", "LTR", "LTR-no-skill")


class ExportError(RuntimeError):
    pass


def git_state(repo: Path = REPO_ROOT) -> dict[str, Any]:
    def run(*args: str) -> str:
        out = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
        return out.stdout.strip() if out.returncode == 0 else ""

    sha = run("rev-parse", "HEAD")
    return {
        "git_sha": sha or None,
        "git_dirty": bool(run("status", "--porcelain")) if sha else None,
    }


def gate_from_results(results: dict[str, Any]) -> dict[str, Any]:
    """Recompute the gate from the stored test numbers (all-queries view)."""
    d = results["test"][GATE_VIEW]["differences"][GATE_PAIR]["ndcg"]
    passed = bool(float(d["lo"]) > 0.0)
    if passed != bool(results["gate"]["passed"]):
        raise ExportError("eval_results.json gate flag disagrees with its own numbers")
    return {
        "rule": results["gate"]["rule"],
        "passed": passed,
        "ltr_ndcg": results["gate"]["ltr_ndcg"],
        "b2_ndcg": results["gate"]["b2_ndcg"],
        "difference": d,
    }


def problem_stats(snapshot_dir: Path, popularity_npz: Path, frozen_at: int) -> ProblemStats:
    """As-of-C solve counts (from the ranking dataset's first solves) for every catalog problem
    with >= 1 solve."""
    catalog = load_catalog(snapshot_dir)
    with np.load(popularity_npz, allow_pickle=False) as z:
        if int(z["n_rows"]) != len(catalog):
            raise ExportError("popularity.npz does not match the snapshot catalog")
        times = SolveTimes(n_rows=len(catalog), rows=z["rows"].copy(), times=z["times"].copy())
    counts = times.counts_at(frozen_at)
    probs = pl.read_parquet(snapshot_dir / "problems.parquet", columns=["problem_key", "index"])
    index_of = dict(zip(probs["problem_key"].to_list(), probs["index"].to_list(), strict=True))
    rows = np.flatnonzero(counts > 0)
    return ProblemStats(
        contest_id=catalog.contest_id[rows].astype(np.int64),
        index=np.array([index_of[catalog.keys[r]] for r in rows], dtype=np.str_),
        key=np.array([catalog.keys[r] for r in rows], dtype=np.str_),
        solves=counts[rows].astype(np.int64),
        frozen_at=frozen_at,
    )


def _metrics(results: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for view, e in results["test"].items():
        out[view] = {
            "queries": e["queries"],
            "methods": {m: e["methods"][m] for m in REPORTED_METHODS if m in e["methods"]},
            "differences": e["differences"],
            "candidate_recall": e["candidate_recall"],
        }
    return out


def export_bundle(
    snapshot_dir: Path,
    *,
    data_dir: Path,
    models_dir: Path,
    reports_dir: Path,
    skill_params_path: Path,
    out_dir: Path = DEFAULT_OUT,
) -> dict[str, Any]:
    manifest = read_manifest(snapshot_dir)
    results: dict[str, Any] = json.loads((reports_dir / RESULTS_FILE).read_text("utf-8"))
    if results["snapshot"] != manifest["version"]:
        raise ExportError(
            f"eval_results.json is for snapshot {results['snapshot']}, not {manifest['version']}"
        )
    gate = gate_from_results(results)
    src_ranker = models_dir / ranker_mod.RANKER_FILE
    if gate["passed"]:
        if sha256_file(src_ranker) != results["files"][ranker_mod.RANKER_FILE]:
            raise ExportError("ranker.txt is not the model that was evaluated on test")
        names = lgb.Booster(model_file=str(src_ranker)).feature_name()
        if names != list(FEATURE_NAMES):
            raise ExportError("ranker feature names differ from FEATURE_SPEC")

    skill_doc = json.loads(skill_params_path.read_text("utf-8"))
    skill = SkillParams.from_dict(skill_doc["params"])
    crawl_ts = int(manifest["crawl_date_ts"])

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / SKILL_FILE).write_text(json.dumps(skill.to_dict(), indent=2) + "\n", "utf-8")
    (out_dir / FEATURE_SPEC_FILE).write_text(json.dumps(feature_spec(), indent=2) + "\n", "utf-8")
    stats = problem_stats(snapshot_dir, data_dir / "popularity.npz", crawl_ts)
    stats.save(out_dir / PROBLEM_STATS_FILE)
    ranker_out = out_dir / RANKER_FILE
    if gate["passed"]:
        shutil.copyfile(src_ranker, ranker_out)
    elif ranker_out.exists():
        ranker_out.unlink()
        logger.warning("gate failed: removed stale ranker.txt", extra={"path": str(ranker_out)})

    files = {
        name: sha256_file(out_dir / name)
        for name in (SKILL_FILE, FEATURE_SPEC_FILE, PROBLEM_STATS_FILE, RANKER_FILE)
        if (out_dir / name).exists()
    }
    metadata: dict[str, Any] = {
        "format": BUNDLE_FORMAT,
        "created_at": datetime.now(UTC).isoformat(),
        "snapshot": manifest["version"],
        "snapshot_content_sha256": manifest.get("content_sha256"),
        "crawl_date": manifest["crawl_date"],
        **git_state(),
        "splits": results["splits"],
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "n_features": len(FEATURE_NAMES),
        "lightgbm_version": results["lightgbm_version"],
        "ranker_params": results["params"],
        "ranker_best_iteration": results["selected"]["best_iteration"],
        "gate_passed": gate["passed"],
        "gate": gate,
        "default_strategy": "ltr" if gate["passed"] else "baseline",
        "headline": {
            "pair": HEADLINE_PAIR,
            "ndcg_all": results["test"]["all"]["differences"][HEADLINE_PAIR]["ndcg"],
            "ndcg_with_positive": results["test"]["with_positive"]["differences"][HEADLINE_PAIR][
                "ndcg"
            ],
        },
        "metrics": {
            "k": results["k"],
            "test": _metrics(results),
            "skill_model_test": skill_doc.get("test"),
        },
        "problem_stats": {"frozen_at": crawl_ts, "problems": len(stats.solves)},
        "eval_protocol_sha256": results["protocol_sha256"],
        "files": files,
    }
    (out_dir / METADATA_FILE).write_text(json.dumps(metadata, indent=2) + "\n", "utf-8")

    # ---- verify: the bundle loads with numpy + json (+ lightgbm for the ranker)
    bundle = load_bundle(out_dir)
    if bundle.use_ranker:
        assert bundle.ranker_path is not None
        booster = lgb.Booster(model_file=str(bundle.ranker_path))
        x = np.zeros((1, len(FEATURE_NAMES)), dtype=np.float32)
        if not np.all(np.isfinite(booster.predict(x))):
            raise ExportError("exported ranker gives non-finite predictions")
    all_files = sorted(p for p in out_dir.iterdir() if p.is_file())
    sizes = {p.name: p.stat().st_size for p in all_files}
    for p in all_files:
        logger.info(
            "bundle file",
            extra={"file": p.name, "bytes": sizes[p.name], "sha256": sha256_file(p)},
        )
    total = sum(sizes.values())
    logger.info(
        "bundle exported",
        extra={
            "path": str(out_dir),
            "gate_passed": gate["passed"],
            "total_bytes": total,
            "ranker": RANKER_FILE in sizes,
        },
    )
    return {"metadata": metadata, "sizes": sizes, "total_bytes": total}
