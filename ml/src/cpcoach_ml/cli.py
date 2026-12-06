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
