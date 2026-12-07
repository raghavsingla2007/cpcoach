"""Configuration of the ``ranking`` section of ``ml/configs/*.yaml`` (tasks 24-27)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ..crawl.config import DEFAULT_CONFIG_PATH, ConfigError


@dataclass(frozen=True)
class LgbmConfig:
    """LightGBM lambdarank settings: fixed parameters + a small grid tuned on validation."""

    fixed: dict[str, Any] = field(default_factory=dict)
    grid: dict[str, list[Any]] = field(default_factory=dict)
    num_boost_round: int = 2000
    early_stopping_rounds: int = 100


@dataclass(frozen=True)
class RankingConfig:
    label_window_days: int
    min_prior_submissions: int
    max_train_queries: int
    seed: int
    workers: int
    skill_params: Path
    data_dir: Path
    models_dir: Path
    reports_dir: Path
    k: int
    bootstrap_resamples: int
    lgbm: LgbmConfig = field(default_factory=LgbmConfig)


def load_ranking_config(path: Path = DEFAULT_CONFIG_PATH) -> RankingConfig:
    raw = yaml.safe_load(path.read_text("utf-8"))
    s = raw.get("ranking") if isinstance(raw, dict) else None
    if not isinstance(s, dict):
        raise ConfigError(f"{path}: missing 'ranking' section")
    base = path.resolve().parent.parent  # relative paths are relative to ml/

    def rel(key: str) -> Path:
        p = Path(str(s[key]))
        return p if p.is_absolute() else base / p

    try:
        lg = s.get("lightgbm") or {}
        cfg = RankingConfig(
            label_window_days=int(s["label_window_days"]),
            min_prior_submissions=int(s["min_prior_submissions"]),
            max_train_queries=int(s["max_train_queries"]),
            seed=int(s["seed"]),
            workers=int(s["workers"]),
            skill_params=rel("skill_params"),
            data_dir=rel("data_dir"),
            models_dir=rel("models_dir"),
            reports_dir=rel("reports_dir"),
            k=int(s["k"]),
            bootstrap_resamples=int(s["bootstrap_resamples"]),
            lgbm=LgbmConfig(
                fixed=dict(lg.get("fixed") or {}),
                grid={str(k): list(v) for k, v in (lg.get("grid") or {}).items()},
                num_boost_round=int(lg.get("num_boost_round", 2000)),
                early_stopping_rounds=int(lg.get("early_stopping_rounds", 100)),
            ),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"invalid ranking config: {exc}") from exc
    if cfg.workers < 1 or cfg.k < 1 or cfg.max_train_queries < 1:
        raise ConfigError("invalid ranking config: workers, k, max_train_queries must be >= 1")
    return cfg
