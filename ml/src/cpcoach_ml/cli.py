"""``cpcoach-ml`` command line (typer)."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Annotated, Any

import typer

from .crawl.config import DEFAULT_CONFIG_PATH, ConfigError, load_config
from .crawl.crawler import CHECKPOINT_FILE, LOG_FILE, run_crawl
from .logs import configure_logging

app = typer.Typer(no_args_is_help=True, add_completion=False)
logger = logging.getLogger("cpcoach_ml.cli")


@app.callback()
def main() -> None:
    """CPCoach ML pipeline: crawl -> dataset -> train -> evaluate -> export."""


@app.command()
def crawl(
    limit: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Dry run: crawl only N sampled users and the N most recent contests "
            "into the dry-run directory (ml/data/raw-dryrun/).",
        ),
    ] = None,
    resume: Annotated[
        bool,
        typer.Option(
            "--resume/--no-resume",
            help="Continue from the checkpoint (default). --no-resume refuses to run if a "
            "checkpoint already exists, instead of mixing two crawls; it never deletes data.",
        ),
    ] = True,
    config: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, help="Crawl config YAML.")
    ] = DEFAULT_CONFIG_PATH,
    log_level: Annotated[str, typer.Option(help="Logging level.")] = "INFO",
) -> None:
    """Crawl Codeforces training data (resumable; safe to Ctrl+C and rerun)."""
    try:
        cfg = load_config(config)
    except ConfigError as exc:
        configure_logging(log_level)
        logger.error("invalid config", extra={"error": str(exc)})
        raise typer.Exit(2) from exc

    out_dir = cfg.dryrun_out_dir if limit else cfg.out_dir
    if not resume and (out_dir / CHECKPOINT_FILE).exists():
        configure_logging(log_level)
        logger.error(
            "checkpoint exists and --no-resume was given; move or delete the directory first",
            extra={"out_dir": str(out_dir)},
        )
        raise typer.Exit(2)

    configure_logging(log_level, out_dir / LOG_FILE)
    try:
        result = asyncio.run(run_crawl(cfg, out_dir, limit=limit))
    except KeyboardInterrupt:
        logger.warning("stopped by Ctrl+C; progress is saved, rerun the same command to resume")
        raise typer.Exit(130) from None
    logger.info(
        "manifest written", extra={"path": str(result.manifest_path), "status": result.status}
    )
    if result.status != "complete":
        raise typer.Exit(1)


@app.command()
def dataset(
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Build from ml/data/raw-dryrun/ into ml/data/snapshots-dryrun/.",
        ),
    ] = False,
    raw_dir: Annotated[
        Path | None,
        typer.Option(file_okay=False, help="Raw crawl directory (overrides the config)."),
    ] = None,
    out_dir: Annotated[
        Path | None,
        typer.Option(file_okay=False, help="Snapshots directory (overrides the config)."),
    ] = None,
    allow_incomplete: Annotated[
        bool, typer.Option(help="Build even if the crawl manifest status is not 'complete'.")
    ] = False,
    force: Annotated[
        bool, typer.Option(help="Rebuild even if an identical snapshot version exists.")
    ] = False,
    config: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, help="Config YAML.")
    ] = DEFAULT_CONFIG_PATH,
    log_level: Annotated[str, typer.Option(help="Logging level.")] = "INFO",
) -> None:
    """Build a versioned, validated Parquet snapshot from the raw crawl."""
    from .dataset import SnapshotError, build_snapshot
    from .dataset.config import load_dataset_config

    configure_logging(log_level)
    try:
        cfg = load_dataset_config(config)
    except ConfigError as exc:
        logger.error("invalid config", extra={"error": str(exc)})
        raise typer.Exit(2) from exc
    src = raw_dir or (cfg.dryrun_raw_dir if dry_run else cfg.raw_dir)
    dst = out_dir or (cfg.dryrun_snapshots_dir if dry_run else cfg.snapshots_dir)
    try:
        result = build_snapshot(src, dst, allow_incomplete=allow_incomplete, force=force)
    except SnapshotError as exc:
        logger.error("snapshot failed", extra={"error": str(exc)})
        raise typer.Exit(1) from exc

    m = result.manifest
    logger.info(
        "snapshot ready" if result.created else "snapshot unchanged",
        extra={"version": result.version, "path": str(result.path), "crawl_date": m["crawl_date"]},
    )
    for name, meta in m["tables"].items():
        logger.info("table", extra={"table": name, "rows": meta["rows"], "sha256": meta["sha256"]})
    logger.info("validation counts", extra=m["validation"]["counts"])


@app.command("skill-eval")
def skill_eval(
    snapshot: Annotated[
        Path | None,
        typer.Option(file_okay=False, help="Snapshot directory (default: the LATEST one)."),
    ] = None,
    workers: Annotated[
        int | None, typer.Option(min=1, help="Processes for the per-user fits.")
    ] = None,
    config: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, help="Config YAML.")
    ] = DEFAULT_CONFIG_PATH,
    log_level: Annotated[str, typer.Option(help="Logging level.")] = "INFO",
) -> None:
    """Tune the skill model on validation, evaluate once on test, write ml/reports/skill.md."""
    from dataclasses import replace

    from .dataset import SnapshotError, latest_snapshot
    from .dataset.config import load_dataset_config
    from .evaluate.config import load_skill_config, load_splits_config
    from .evaluate.skill_report import run_skill_eval

    configure_logging(log_level)
    try:
        skill_cfg = load_skill_config(config)
        splits_cfg = load_splits_config(config)
        snapshot_dir = snapshot or latest_snapshot(load_dataset_config(config).snapshots_dir)
    except (ConfigError, SnapshotError) as exc:
        logger.error("cannot start", extra={"error": str(exc)})
        raise typer.Exit(2) from exc
    if workers is not None:
        skill_cfg = replace(skill_cfg, workers=workers)
    result = run_skill_eval(snapshot_dir, skill_cfg, splits_cfg)
    full = result.test_metrics["full"]
    logger.info(
        "skill eval done",
        extra={
            "report": str(result.report_path),
            "params": str(result.params_path),
            "test_log_loss": round(full["log_loss"], 4),
            "test_auc": round(full["auc"], 4),
        },
    )


def _ranking_inputs(config: Path, snapshot: Path | None) -> tuple[Any, Any, Path]:
    """(RankingConfig, Splits, snapshot dir) or exit 2."""
    from .dataset import SnapshotError, latest_snapshot
    from .dataset.config import load_dataset_config
    from .dataset.load import read_manifest
    from .evaluate.config import load_splits_config
    from .train.config import load_ranking_config

    try:
        cfg = load_ranking_config(config)
        splits_cfg = load_splits_config(config)
        snapshot_dir = snapshot or latest_snapshot(load_dataset_config(config).snapshots_dir)
        splits = splits_cfg.splits(int(read_manifest(snapshot_dir)["crawl_date_ts"]))
    except (ConfigError, SnapshotError) as exc:
        logger.error("cannot start", extra={"error": str(exc)})
        raise typer.Exit(2) from exc
    return cfg, splits, snapshot_dir


@app.command()
def queries(
    snapshot: Annotated[
        Path | None,
        typer.Option(file_okay=False, help="Snapshot directory (default: the LATEST one)."),
    ] = None,
    workers: Annotated[int | None, typer.Option(min=1, help="Worker processes.")] = None,
    config: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, help="Config YAML.")
    ] = DEFAULT_CONFIG_PATH,
    log_level: Annotated[str, typer.Option(help="Logging level.")] = "INFO",
) -> None:
    """Build the time-split ranking queries with graded labels (ml/data/ranking/<snapshot>/)."""
    from dataclasses import replace

    from .train.queries import SPLIT_NAMES, build_ranking_dataset

    configure_logging(log_level)
    cfg, splits, snapshot_dir = _ranking_inputs(config, snapshot)
    if workers is not None:
        cfg = replace(cfg, workers=workers)
    result = build_ranking_dataset(snapshot_dir, cfg, splits)
    for s in SPLIT_NAMES:
        summary = result.meta["splits_summary"][s]
        logger.info(
            "split",
            extra={
                "split": s,
                **{k: v for k, v in summary.items() if not isinstance(v, dict)},
                **{f"pos_grade_{g}": n for g, n in summary["positive_grades"].items()},
            },
        )


@app.command("rank-baselines")
def rank_baselines(
    split: Annotated[
        str, typer.Option(help="train or validation (test is only read by `make eval`).")
    ] = "validation",
    snapshot: Annotated[
        Path | None,
        typer.Option(file_okay=False, help="Snapshot directory (default: the LATEST one)."),
    ] = None,
    config: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, help="Config YAML.")
    ] = DEFAULT_CONFIG_PATH,
    log_level: Annotated[str, typer.Option(help="Logging level.")] = "INFO",
) -> None:
    """Evaluate B1 (popularity) and B2 (heuristic) on train or validation queries."""
    import json

    from .evaluate.ranking import baseline_scores, evaluate_split
    from .train.queries import dataset_dir, load_split

    configure_logging(log_level)
    if split not in ("train", "validation"):
        logger.error("refusing to read the test split here; use `make eval`")
        raise typer.Exit(2)
    cfg, _, snapshot_dir = _ranking_inputs(config, snapshot)
    data = dataset_dir(cfg, snapshot_dir)
    s = load_split(data, split)
    result = evaluate_split(
        s,
        baseline_scores(s),
        k=cfg.k,
        resamples=cfg.bootstrap_resamples,
        seed=cfg.seed,
        pairs=[("B3", "B2"), ("B2", "B1")],
    )
    path = data / f"baselines_{split}.json"
    path.write_text(json.dumps(result, indent=2) + "\n", "utf-8")
    for name, m in result["methods"].items():
        logger.info(
            "baseline",
            extra={
                "split": split,
                "method": name,
                **{
                    f"{metric}@{cfg.k}": f"{e['mean']:.4f} [{e['lo']:.4f}, {e['hi']:.4f}]"
                    for metric, e in m.items()
                },
            },
        )
    d = result["differences"]["B3-B2"]["ndcg"]
    logger.info(
        "paired B3-B2",
        extra={"ndcg": f"{d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]", "path": str(path)},
    )


@app.command()
def train(
    snapshot: Annotated[
        Path | None,
        typer.Option(file_okay=False, help="Snapshot directory (default: the LATEST one)."),
    ] = None,
    config: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, help="Config YAML.")
    ] = DEFAULT_CONFIG_PATH,
    log_level: Annotated[str, typer.Option(help="Logging level.")] = "INFO",
) -> None:
    """Tune LightGBM lambdarank on validation; save ranker + ablation (never reads test)."""
    from .train.queries import dataset_dir
    from .train.ranker import train_rankers

    configure_logging(log_level)
    cfg, _, snapshot_dir = _ranking_inputs(config, snapshot)
    summary = train_rankers(dataset_dir(cfg, snapshot_dir), cfg.models_dir / snapshot_dir.name, cfg)
    v = summary["validation"]["all"]["methods"]
    logger.info(
        "trained",
        extra={
            "selected": summary["selected"],
            **{f"val_ndcg_{m}": round(e["ndcg"]["mean"], 4) for m, e in v.items()},
            "seconds": summary["train_seconds"]["all"],
        },
    )


@app.command("eval")
def eval_(
    snapshot: Annotated[
        Path | None,
        typer.Option(file_okay=False, help="Snapshot directory (default: the LATEST one)."),
    ] = None,
    allow_rerun: Annotated[
        bool,
        typer.Option(
            help="Evaluate test again for the same ranker (reporting fixes only; recorded)."
        ),
    ] = False,
    config: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, help="Config YAML.")
    ] = DEFAULT_CONFIG_PATH,
    log_level: Annotated[str, typer.Option(help="Logging level.")] = "INFO",
) -> None:
    """The single test evaluation of the pre-declared set -> ml/reports/eval.md."""
    from .evaluate.ranking_report import EvalError, run_eval, summary_fields
    from .train.queries import dataset_dir

    configure_logging(log_level)
    cfg, _, snapshot_dir = _ranking_inputs(config, snapshot)
    try:
        r = run_eval(
            dataset_dir(cfg, snapshot_dir),
            cfg.models_dir / snapshot_dir.name,
            cfg,
            allow_rerun=allow_rerun,
        )
    except EvalError as exc:
        logger.error("eval refused", extra={"error": str(exc)})
        raise typer.Exit(2) from exc
    logger.info("test evaluated", extra=summary_fields(r))


@app.command("export-model")
def export_model(
    snapshot: Annotated[
        Path | None,
        typer.Option(file_okay=False, help="Snapshot directory (default: the LATEST one)."),
    ] = None,
    out_dir: Annotated[
        Path | None, typer.Option(file_okay=False, help="Bundle directory (apps/api/models).")
    ] = None,
    config: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, help="Config YAML.")
    ] = DEFAULT_CONFIG_PATH,
    log_level: Annotated[str, typer.Option(help="Logging level.")] = "INFO",
) -> None:
    """Export the gated bundle: ranker.txt only if LTR - B2 NDCG@10 CI lower bound > 0."""
    from .export.bundle import DEFAULT_OUT, ExportError, export_bundle
    from .train.queries import dataset_dir

    configure_logging(log_level)
    cfg, _, snapshot_dir = _ranking_inputs(config, snapshot)
    try:
        result = export_bundle(
            snapshot_dir,
            data_dir=dataset_dir(cfg, snapshot_dir),
            models_dir=cfg.models_dir / snapshot_dir.name,
            reports_dir=cfg.reports_dir,
            skill_params_path=cfg.skill_params,
            out_dir=out_dir or DEFAULT_OUT,
        )
    except ExportError as exc:
        logger.error("export refused", extra={"error": str(exc)})
        raise typer.Exit(1) from exc
    if not result["metadata"]["gate_passed"]:
        logger.warning(
            "GATE FAILED: no ranker.txt exported; the API serves B2 (PLAN.md §5.5). "
            "Say so on the model card."
        )


@app.command("rating-eval")
def rating_eval(
    snapshot: Annotated[
        Path | None,
        typer.Option(file_okay=False, help="Snapshot directory (default: the LATEST one)."),
    ] = None,
    contests: Annotated[int, typer.Option(min=1, help="Most recent rated contests.")] = 50,
    config: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, help="Config YAML.")
    ] = DEFAULT_CONFIG_PATH,
    log_level: Annotated[str, typer.Option(help="Logging level.")] = "INFO",
) -> None:
    """Validate core.rating against crawled rating changes -> ml/reports/rating_formula.md."""
    from .dataset import SnapshotError, latest_snapshot
    from .dataset.config import load_dataset_config
    from .evaluate.config import load_skill_config
    from .evaluate.rating_formula import run_rating_eval

    configure_logging(log_level)
    try:
        snapshot_dir = snapshot or latest_snapshot(load_dataset_config(config).snapshots_dir)
        reports_dir = load_skill_config(config).reports_dir
    except (ConfigError, SnapshotError) as exc:
        logger.error("cannot start", extra={"error": str(exc)})
        raise typer.Exit(2) from exc
    r = run_rating_eval(snapshot_dir, reports_dir, contests)
    est = r["overall"]["first_timers_out"]["established"]
    logger.info(
        "rating formula validated",
        extra={
            "contests": r["n_contests"],
            "established_mae": round(est["mae"], 3),
            "established_exact": round(est["exact"], 4),
            "seconds": r["seconds"],
        },
    )


@app.command("record-rating-fixture")
def record_rating_fixture(
    contest_id: Annotated[int, typer.Option(help="Contest to record.")],
    out_dir: Annotated[Path, typer.Option(file_okay=False, help="Fixture directory.")] = Path(
        "packages/core/tests/fixtures/cf"
    ),
    snapshot: Annotated[
        Path | None,
        typer.Option(file_okay=False, help="Snapshot directory (default: the LATEST one)."),
    ] = None,
    config: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, help="Config YAML.")
    ] = DEFAULT_CONFIG_PATH,
    log_level: Annotated[str, typer.Option(help="Logging level.")] = "INFO",
) -> None:
    """Record one contest.ratingChanges response (1 Codeforces call) as a test fixture."""
    from .dataset import SnapshotError, latest_snapshot
    from .dataset.config import load_dataset_config
    from .evaluate.rating_formula import fetch_rating_changes, write_fixture

    configure_logging(log_level)
    try:
        snapshot_dir = snapshot or latest_snapshot(load_dataset_config(config).snapshots_dir)
    except (ConfigError, SnapshotError) as exc:
        logger.error("cannot start", extra={"error": str(exc)})
        raise typer.Exit(2) from exc
    result = asyncio.run(fetch_rating_changes(contest_id))
    for path in write_fixture(result, contest_id, snapshot_dir, out_dir):
        logger.info("fixture written", extra={"path": str(path), "bytes": path.stat().st_size})
