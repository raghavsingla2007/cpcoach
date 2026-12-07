"""Dataset configuration (section ``dataset`` of ``ml/configs/*.yaml``)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from ..crawl.config import DEFAULT_CONFIG_PATH, ConfigError, load_config


@dataclass(frozen=True)
class DatasetConfig:
    raw_dir: Path
    dryrun_raw_dir: Path
    snapshots_dir: Path
    dryrun_snapshots_dir: Path


def load_dataset_config(path: Path = DEFAULT_CONFIG_PATH) -> DatasetConfig:
    crawl = load_config(path)  # raw dirs come from the crawl section (one source of truth)
    raw = yaml.safe_load(path.read_text("utf-8"))
    section = raw.get("dataset") if isinstance(raw, dict) else None
    if not isinstance(section, dict):
        raise ConfigError(f"{path}: missing 'dataset' section")
    base = path.resolve().parent.parent  # relative paths are relative to ml/
    try:
        return DatasetConfig(
            raw_dir=crawl.out_dir,
            dryrun_raw_dir=crawl.dryrun_out_dir,
            snapshots_dir=_resolve(base, section["snapshots_dir"]),
            dryrun_snapshots_dir=_resolve(base, section["dryrun_snapshots_dir"]),
        )
    except KeyError as exc:
        raise ConfigError(f"invalid dataset config: missing {exc}") from exc


def _resolve(base: Path, value: object) -> Path:
    p = Path(str(value))
    return p if p.is_absolute() else base / p
