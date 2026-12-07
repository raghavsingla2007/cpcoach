"""``cpcoach-ml`` command line (typer)."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Annotated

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
