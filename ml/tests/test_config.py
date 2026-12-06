from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from cpcoach_ml.crawl.config import (
    DEFAULT_CONFIG_PATH,
    ConfigError,
    load_config,
    parse_crawl_config,
)


def _default_raw() -> dict[str, Any]:
    raw: dict[str, Any] = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text("utf-8"))["crawl"]
    return raw


def test_default_config_is_valid() -> None:
    cfg = load_config()
    assert cfg.sample.size == 3000
    assert cfg.sample.min_rated_contests == 10
    assert cfg.min_interval_seconds >= 2.1
    assert cfg.out_dir == DEFAULT_CONFIG_PATH.parent.parent / "data" / "raw"
    assert cfg.dryrun_out_dir.name == "raw-dryrun"
    mid = sum(b.share for b in cfg.sample.bands if b.min_rating and 1200 <= b.min_rating < 2100)
    assert mid > 0.5  # 1200-2100 is oversampled


def test_rejects_interval_below_codeforces_limit(tmp_path: Path) -> None:
    raw = _default_raw() | {"min_interval_seconds": 1.0}
    with pytest.raises(ConfigError, match="min_interval"):
        parse_crawl_config(raw, base_dir=tmp_path)


def test_rejects_shares_not_summing_to_one(tmp_path: Path) -> None:
    raw = _default_raw()
    raw["sample"]["bands"][0]["share"] = 0.9
    with pytest.raises(ConfigError, match="sum to 1"):
        parse_crawl_config(raw, base_dir=tmp_path)


def test_rejects_overlapping_bands(tmp_path: Path) -> None:
    raw = _default_raw()
    raw["sample"]["bands"][1]["min"] = 1100
    with pytest.raises(ConfigError, match="overlap"):
        parse_crawl_config(raw, base_dir=tmp_path)
