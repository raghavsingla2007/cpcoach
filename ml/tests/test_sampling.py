from __future__ import annotations

from dataclasses import replace
from typing import Any

from cpcoach_ml.crawl.config import Band, CrawlConfig
from cpcoach_ml.crawl.sampling import (
    Candidate,
    SampleResult,
    allocate_quotas,
    eligible_candidates,
    stratified_sample,
)

BANDS = (
    Band("low", None, 1200, 0.25),
    Band("mid", 1200, 1600, 0.5),
    Band("high", 1600, None, 0.25),
)


NOW = 1_790_000_000


def _population(n_per_band: int = 50) -> list[Candidate]:
    out = []
    for i in range(n_per_band):
        out.append(Candidate(f"low{i}", 900 + i, NOW, 20))
        out.append(Candidate(f"mid{i}", 1300 + i, NOW, 20))
        out.append(Candidate(f"high{i}", 2000 + i, NOW, 20))
    return out


def test_sample_is_deterministic_for_a_fixed_seed(config: CrawlConfig) -> None:
    cfg = replace(config.sample, size=40)
    a = stratified_sample(_population(), cfg)
    b = stratified_sample(_population(), cfg)
    assert a.handles == b.handles
    assert len(a.handles) == 40 == len(set(a.handles))


def test_sample_does_not_depend_on_input_order(config: CrawlConfig) -> None:
    cfg = replace(config.sample, size=40)
    pop = _population()
    assert stratified_sample(pop, cfg).handles == stratified_sample(pop[::-1], cfg).handles


def test_different_seed_gives_different_sample(config: CrawlConfig) -> None:
    cfg = replace(config.sample, size=40)
    a = stratified_sample(_population(), cfg)
    b = stratified_sample(_population(), replace(cfg, seed=cfg.seed + 1))
    assert a.handles != b.handles


def test_quotas_follow_shares_and_oversample_mid_band(config: CrawlConfig) -> None:
    cfg = replace(config.sample, size=40)
    result = stratified_sample(_population(), cfg)
    assert result.quotas == {"low": 10, "mid": 20, "high": 10}
    drawn = {
        band: sum(1 for h in result.handles if result.band_of[h] == band) for band in result.quotas
    }
    assert drawn == result.quotas


def test_short_band_quota_is_redistributed() -> None:
    quotas = allocate_quotas(100, BANDS, {"low": 5, "mid": 500, "high": 500})
    assert quotas["low"] == 5
    assert sum(quotas.values()) == 100
    assert quotas["mid"] > quotas["high"]  # leftover still follows the shares (0.5 vs 0.25)


def test_sample_capped_by_population() -> None:
    assert allocate_quotas(100, BANDS, {"low": 3, "mid": 4, "high": 0}) == {
        "low": 3,
        "mid": 4,
        "high": 0,
    }


def test_eligibility_filters(config: CrawlConfig, world: Any, now: int) -> None:
    counts = {u["handle"]: 4 for u in world.users}
    counts["newbie"] = 1
    stats: dict[str, int] = {}
    cands = eligible_candidates(world.users, counts, config.sample, now_ts=now, stats=stats)
    handles = {c.handle for c in cands}
    assert handles == {f"u{i:02d}" for i in range(12)}
    assert stats == {
        "total": 15,
        "no_rating": 1,
        "too_few_contests": 1,
        "offline": 1,
        "eligible": 12,
    }


def test_sample_json_round_trip(config: CrawlConfig) -> None:
    cfg = replace(config.sample, size=12)
    result = stratified_sample(_population(4), cfg, stats={"eligible": 12})
    assert SampleResult.from_json(result.to_json()) == result
