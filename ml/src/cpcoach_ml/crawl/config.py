"""Crawl configuration loaded from ``ml/configs/*.yaml`` (section ``crawl``)."""

from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import yaml

from cpcoach_cf_client import DEFAULT_MIN_INTERVAL_SECONDS

ML_ROOT = Path(__file__).resolve().parents[3]  # .../ml
DEFAULT_CONFIG_PATH = ML_ROOT / "configs" / "default.yaml"


class ConfigError(ValueError):
    """The crawl configuration is invalid."""


@dataclass(frozen=True)
class Band:
    name: str
    min_rating: int | None  # inclusive; None = unbounded
    max_rating: int | None  # exclusive; None = unbounded
    share: float

    def contains(self, rating: int) -> bool:
        lo_ok = self.min_rating is None or rating >= self.min_rating
        hi_ok = self.max_rating is None or rating < self.max_rating
        return lo_ok and hi_ok


@dataclass(frozen=True)
class SampleConfig:
    size: int
    seed: int
    min_rated_contests: int
    online_within_days: int
    bands: tuple[Band, ...]


@dataclass(frozen=True)
class CrawlConfig:
    out_dir: Path
    dryrun_out_dir: Path
    min_interval_seconds: float
    timeout_seconds: float
    read_timeout_seconds: float
    max_item_attempts: int
    abort_after_consecutive_failures: int
    progress_every_seconds: float
    rated_list_active_only: bool
    rated_list_include_retired: bool
    contests_since: date
    sample: SampleConfig

    @property
    def contests_since_ts(self) -> int:
        return int(datetime.combine(self.contests_since, datetime.min.time(), UTC).timestamp())

    def to_json(self) -> dict[str, Any]:
        """JSON-friendly snapshot (stored in the crawl manifest)."""
        data = asdict(self)
        data["out_dir"] = str(self.out_dir)
        data["dryrun_out_dir"] = str(self.dryrun_out_dir)
        data["contests_since"] = self.contests_since.isoformat()
        return data


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> CrawlConfig:
    try:
        raw = yaml.safe_load(path.read_text("utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read config {path}: {exc}") from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("crawl"), dict):
        raise ConfigError(f"{path}: missing 'crawl' section")
    # Relative paths are relative to the ml/ directory (configs/ lives inside it).
    return parse_crawl_config(raw["crawl"], base_dir=path.resolve().parent.parent)


def parse_crawl_config(c: dict[str, Any], *, base_dir: Path) -> CrawlConfig:
    try:
        sample_raw = c["sample"]
        bands = tuple(
            Band(
                name=str(b["name"]),
                min_rating=None if b.get("min") is None else int(b["min"]),
                max_rating=None if b.get("max") is None else int(b["max"]),
                share=float(b["share"]),
            )
            for b in sample_raw["bands"]
        )
        since = c["contests"]["since"]
        cfg = CrawlConfig(
            out_dir=_resolve(base_dir, c["out_dir"]),
            dryrun_out_dir=_resolve(base_dir, c["dryrun_out_dir"]),
            min_interval_seconds=float(c["min_interval_seconds"]),
            timeout_seconds=float(c["timeout_seconds"]),
            read_timeout_seconds=float(c["read_timeout_seconds"]),
            max_item_attempts=int(c["max_item_attempts"]),
            abort_after_consecutive_failures=int(c["abort_after_consecutive_failures"]),
            progress_every_seconds=float(c["progress_every_seconds"]),
            rated_list_active_only=bool(c["rated_list"]["active_only"]),
            rated_list_include_retired=bool(c["rated_list"]["include_retired"]),
            contests_since=since if isinstance(since, date) else date.fromisoformat(str(since)),
            sample=SampleConfig(
                size=int(sample_raw["size"]),
                seed=int(sample_raw["seed"]),
                min_rated_contests=int(sample_raw["min_rated_contests"]),
                online_within_days=int(sample_raw["online_within_days"]),
                bands=bands,
            ),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"invalid crawl config: {exc!r}") from exc
    _validate(cfg)
    return cfg


def _resolve(base_dir: Path, value: Any) -> Path:
    p = Path(str(value))
    return p if p.is_absolute() else base_dir / p


def _validate(cfg: CrawlConfig) -> None:
    if cfg.min_interval_seconds < DEFAULT_MIN_INTERVAL_SECONDS:
        raise ConfigError(
            f"min_interval_seconds must be >= {DEFAULT_MIN_INTERVAL_SECONDS} (Codeforces limit)"
        )
    if cfg.max_item_attempts < 1 or cfg.abort_after_consecutive_failures < 1:
        raise ConfigError("max_item_attempts and abort_after_consecutive_failures must be >= 1")
    s = cfg.sample
    if s.size < 1 or s.min_rated_contests < 0 or s.online_within_days < 1:
        raise ConfigError("sample.size and online_within_days must be >= 1")
    if not s.bands:
        raise ConfigError("sample.bands must not be empty")
    if len({b.name for b in s.bands}) != len(s.bands):
        raise ConfigError("sample band names must be unique")
    if any(b.share <= 0 for b in s.bands) or not math.isclose(
        sum(b.share for b in s.bands), 1.0, abs_tol=1e-6
    ):
        raise ConfigError("sample band shares must be positive and sum to 1")
    for b in s.bands:
        if b.min_rating is not None and b.max_rating is not None and b.min_rating >= b.max_rating:
            raise ConfigError(f"band {b.name}: min must be < max")
    # Bands must not overlap (in config order, sorted by lower bound).
    ordered = sorted(s.bands, key=lambda b: -math.inf if b.min_rating is None else b.min_rating)
    for prev, cur in itertools.pairwise(ordered):
        prev_hi = math.inf if prev.max_rating is None else prev.max_rating
        cur_lo = -math.inf if cur.min_rating is None else cur.min_rating
        if cur_lo < prev_hi:
            raise ConfigError(f"bands {prev.name} and {cur.name} overlap")
