"""Deterministic stratified sampling of Codeforces users for the training crawl.

Eligibility (PLAN.md §4): a current rating, at least ``min_rated_contests`` rated contests
(counted from the crawled ``contest.ratingChanges``), and online within ``online_within_days``
of the crawl start. Eligible users are bucketed by current rating into the configured bands.

Quotas are allocated with the Sainte-Laguë method over the band shares, capped at each band's
eligible population, so a short band's leftover quota flows to the others in proportion to
their shares. Within a band, users are sorted by handle before a seeded draw, so the result
depends only on the seed and the set of eligible users, not on the input order.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .config import Band, SampleConfig

SECONDS_PER_DAY = 86_400


@dataclass(frozen=True)
class Candidate:
    handle: str
    rating: int
    last_online: int
    rated_contests: int


@dataclass(frozen=True)
class SampleResult:
    handles: tuple[str, ...]  # final crawl order (seeded shuffle)
    band_of: dict[str, str]
    population: dict[str, int]  # eligible users per band
    quotas: dict[str, int]  # users drawn per band
    seed: int
    stats: dict[str, int] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "size": len(self.handles),
            "population": self.population,
            "quotas": self.quotas,
            "stats": self.stats,
            "users": [{"handle": h, "band": self.band_of[h]} for h in self.handles],
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> SampleResult:
        users = data["users"]
        return cls(
            handles=tuple(u["handle"] for u in users),
            band_of={u["handle"]: u["band"] for u in users},
            population=dict(data["population"]),
            quotas=dict(data["quotas"]),
            seed=int(data["seed"]),
            stats=dict(data.get("stats", {})),
        )


def band_for(rating: int, bands: Iterable[Band]) -> Band | None:
    for band in bands:
        if band.contains(rating):
            return band
    return None


def eligible_candidates(
    users: Iterable[Mapping[str, Any]],
    rated_counts: Mapping[str, int],
    cfg: SampleConfig,
    *,
    now_ts: int,
    stats: dict[str, int] | None = None,
) -> list[Candidate]:
    """Filter raw ``user.ratedList`` objects to sampling candidates."""
    cutoff = now_ts - cfg.online_within_days * SECONDS_PER_DAY
    counters = stats if stats is not None else {}
    for key in ("total", "no_rating", "too_few_contests", "offline", "eligible"):
        counters.setdefault(key, 0)
    out: list[Candidate] = []
    for u in users:
        counters["total"] += 1
        handle = u.get("handle")
        rating = u.get("rating")
        if not isinstance(handle, str) or not isinstance(rating, int):
            counters["no_rating"] += 1
            continue
        n = rated_counts.get(handle, 0)
        if n < cfg.min_rated_contests:
            counters["too_few_contests"] += 1
            continue
        last_online = u.get("lastOnlineTimeSeconds")
        if not isinstance(last_online, int) or last_online < cutoff:
            counters["offline"] += 1
            continue
        counters["eligible"] += 1
        out.append(Candidate(handle, rating, last_online, n))
    return out


def allocate_quotas(
    size: int, bands: tuple[Band, ...], population: Mapping[str, int]
) -> dict[str, int]:
    """Sainte-Laguë allocation of ``size`` seats by band share, capped at each population."""
    quotas = {b.name: 0 for b in bands}
    remaining = min(size, sum(population.get(b.name, 0) for b in bands))
    for _ in range(remaining):
        best: Band | None = None
        best_score = -1.0
        for b in bands:  # ties resolve to the first band in config order
            if quotas[b.name] >= population.get(b.name, 0):
                continue
            score = b.share / (2 * quotas[b.name] + 1)
            if score > best_score:
                best, best_score = b, score
        assert best is not None  # remaining <= total population
        quotas[best.name] += 1
    return quotas


def stratified_sample(
    candidates: Iterable[Candidate], cfg: SampleConfig, *, stats: dict[str, int] | None = None
) -> SampleResult:
    by_band: dict[str, list[str]] = {b.name: [] for b in cfg.bands}
    for c in candidates:
        band = band_for(c.rating, cfg.bands)
        if band is not None:
            by_band[band.name].append(c.handle)
    for handles in by_band.values():
        handles.sort()
    population = {name: len(h) for name, h in by_band.items()}
    quotas = allocate_quotas(cfg.size, cfg.bands, population)

    rng = random.Random(cfg.seed)
    chosen: list[str] = []
    band_of: dict[str, str] = {}
    for band in cfg.bands:
        picked = rng.sample(by_band[band.name], quotas[band.name])
        chosen.extend(picked)
        band_of.update(dict.fromkeys(picked, band.name))
    rng.shuffle(chosen)  # any prefix (e.g. --limit N) is itself a mixed-band sample
    return SampleResult(
        handles=tuple(chosen),
        band_of=band_of,
        population=population,
        quotas=quotas,
        seed=cfg.seed,
        stats=dict(stats or {}),
    )
