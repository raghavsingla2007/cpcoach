"""Configuration of the ``splits`` and ``skill`` sections of ``ml/configs/*.yaml``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from ..crawl.config import DEFAULT_CONFIG_PATH, ConfigError
from ..splits import Splits, make_splits


@dataclass(frozen=True)
class SplitsConfig:
    test_months: int
    validation_months: int
    purge_days: int
    train_from: date

    def splits(self, crawl_date_ts: int) -> Splits:
        return make_splits(
            crawl_date_ts,
            test_months=self.test_months,
            validation_months=self.validation_months,
            purge_days=self.purge_days,
            train_from=self.train_from,
        )


@dataclass(frozen=True)
class SkillEvalConfig:
    label_window_days: int
    anchor_step_days: int
    workers: int
    bootstrap_resamples: int
    seed: int
    reports_dir: Path
    grid_tau: tuple[float, ...]
    grid_h_days: tuple[float | None, ...]
    grid_tau_global: tuple[float, ...]
    rounds: int
    unrated_mean: float
    unrated_sd: float


def _section(path: Path, name: str) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text("utf-8"))
    section = raw.get(name) if isinstance(raw, dict) else None
    if not isinstance(section, dict):
        raise ConfigError(f"{path}: missing '{name}' section")
    return section


def load_splits_config(path: Path = DEFAULT_CONFIG_PATH) -> SplitsConfig:
    s = _section(path, "splits")
    try:
        return SplitsConfig(
            test_months=int(s["test_months"]),
            validation_months=int(s["validation_months"]),
            purge_days=int(s["purge_days"]),
            train_from=date.fromisoformat(str(s["train_from"])),
        )
    except (KeyError, ValueError) as exc:
        raise ConfigError(f"invalid splits config: {exc}") from exc


def load_skill_config(path: Path = DEFAULT_CONFIG_PATH) -> SkillEvalConfig:
    s = _section(path, "skill")
    base = path.resolve().parent.parent  # relative paths are relative to ml/
    try:
        grid, fixed = s["grid"], s["fixed"]
        reports = Path(str(s["reports_dir"]))
        cfg = SkillEvalConfig(
            label_window_days=int(s["label_window_days"]),
            anchor_step_days=int(s["anchor_step_days"]),
            workers=int(s["workers"]),
            bootstrap_resamples=int(s["bootstrap_resamples"]),
            seed=int(s["seed"]),
            reports_dir=reports if reports.is_absolute() else base / reports,
            grid_tau=tuple(float(x) for x in grid["tau"]),
            grid_h_days=tuple(None if x is None else float(x) for x in grid["h_days"]),
            grid_tau_global=tuple(float(x) for x in grid["tau_global"]),
            rounds=int(s["rounds"]),
            unrated_mean=float(fixed["unrated_mean"]),
            unrated_sd=float(fixed["unrated_sd"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"invalid skill config: {exc}") from exc
    if cfg.workers < 1 or cfg.rounds < 1 or not cfg.grid_tau or not cfg.grid_h_days:
        raise ConfigError("invalid skill config: workers/rounds >= 1 and non-empty grids")
    return cfg
