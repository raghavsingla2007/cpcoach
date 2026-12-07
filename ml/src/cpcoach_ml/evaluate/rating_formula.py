"""Validate ``cpcoach_core.rating`` against real rating changes (PLAN.md §5.8, roadmap task 29).

For the ``n_contests`` most recent rated contests in the snapshot's ``contest.ratingChanges``,
every rated participant's change is recomputed from (old rating, standings rank) and compared
with the published ``new_rating - old_rating``.

**Participant groups.** ``prior`` = the participant's rated contests before this one (counted in
the crawl, which holds every rated contest since 2019); a *new-system account* is one whose
first rating change starts from a displayed 0 (``core.rating_history``):

* ``established``: >= 6 prior rated contests (the headline numbers; PLAN.md §5.8);
* ``new_1_5``: new-system accounts with 1-5 prior contests: computed at their effective rating
  (displayed + hidden offset); the displayed change adds that contest's bonus;
* ``first``: the participant's first rated contest.

**Variants.** ``published``: Mike Mirzayanov's published algorithm with every participant in one
pool. ``first_timers_out``: two calculations, everyone else rated in a pool without the
first-time participants, who are rated among all participants; this matches the published
changes far better (see the report).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from cpcoach_core.rating import compute_deltas, displayed_delta, first_timers_out_of_pool
from cpcoach_core.rating_history import NEW_ACCOUNT_OFFSET

from ..dataset.load import read_manifest

logger = logging.getLogger(__name__)

GROUPS = ("established", "new_1_5", "first")
VARIANTS = ("first_timers_out", "published")
REPORT_FILE = "rating_formula.md"
RESULTS_FILE = "rating_formula.json"


@dataclass(frozen=True)
class ContestData:
    contest_id: int
    name: str
    rated_at: int
    handle: list[str]
    rank: npt.NDArray[np.int64]
    old: npt.NDArray[np.int64]
    new: npt.NDArray[np.int64]
    prior: npt.NDArray[np.int64]
    new_account: npt.NDArray[np.bool_]

    @property
    def effective_old(self) -> npt.NDArray[np.int64]:
        off = np.array(NEW_ACCOUNT_OFFSET, dtype=np.int64)
        out: npt.NDArray[np.int64] = np.where(
            self.new_account, self.old + off[np.minimum(self.prior, len(off) - 1)], self.old
        )
        return out

    def group_masks(self) -> dict[str, npt.NDArray[np.bool_]]:
        return {
            "established": self.prior >= 6,
            "new_1_5": self.new_account & (self.prior >= 1) & (self.prior < 6),
            "first": self.prior == 0,
        }


def load_contests(snapshot_dir: Path, n_contests: int) -> list[ContestData]:
    rc = (
        pl.read_parquet(snapshot_dir / "rating_changes.parquet")
        .sort("handle", "rated_at", "contest_id")
        .with_columns(
            pl.int_range(pl.len()).over("handle").alias("prior"),
            (pl.col("old_rating").first().over("handle") == 0).alias("new_account"),
        )
    )
    names = dict(
        pl.read_parquet(snapshot_dir / "contests.parquet", columns=["id", "name"]).iter_rows()
    )
    recent = (
        rc.group_by("contest_id")
        .agg(pl.col("rated_at").max().alias("t"))
        .sort("t", "contest_id", descending=True)
        .head(n_contests)
    )
    out = []
    for cid, t in recent.iter_rows():
        c = rc.filter(pl.col("contest_id") == cid).sort("rank", "handle")
        out.append(
            ContestData(
                contest_id=int(cid),
                name=str(names.get(cid, f"contest {cid}")),
                rated_at=int(t),
                handle=c["handle"].to_list(),
                rank=c["rank"].to_numpy().astype(np.int64),
                old=c["old_rating"].to_numpy().astype(np.int64),
                new=c["new_rating"].to_numpy().astype(np.int64),
                prior=c["prior"].to_numpy().astype(np.int64),
                new_account=c["new_account"].to_numpy().astype(np.bool_),
            )
        )
    return out


def predict(c: ContestData, variant: str) -> npt.NDArray[np.int64]:
    """Predicted *displayed* rating change of every participant."""
    pool = first_timers_out_of_pool(c.prior) if variant == "first_timers_out" else None
    d = compute_deltas(c.effective_old, c.rank, in_pool=pool)
    out: npt.NDArray[np.int64] = np.where(c.new_account, displayed_delta(d, c.prior), d)
    return out


def _stats(err: npt.NDArray[np.int64]) -> dict[str, float]:
    a = np.abs(err)
    if len(a) == 0:
        return {"n": 0, "mae": float("nan"), "median_ae": float("nan"), "exact": float("nan"),
                "within_2": float("nan"), "bias": float("nan")}  # fmt: skip
    return {
        "n": len(a),
        "mae": float(a.mean()),
        "median_ae": float(np.median(a)),
        "exact": float((a == 0).mean()),
        "within_2": float((a <= 2).mean()),
        "bias": float(np.median(err)),
    }


def run_rating_eval(snapshot_dir: Path, reports_dir: Path, n_contests: int = 50) -> dict[str, Any]:
    t0 = time.perf_counter()
    manifest = read_manifest(snapshot_dir)
    contests = load_contests(snapshot_dir, n_contests)
    per_contest: list[dict[str, Any]] = []
    pooled: dict[str, dict[str, list[npt.NDArray[np.int64]]]] = {
        v: {g: [] for g in GROUPS} for v in VARIANTS
    }
    for c in contests:
        actual = c.new - c.old
        row: dict[str, Any] = {"contest_id": c.contest_id, "name": c.name, "n": len(c.rank)}
        masks = c.group_masks()
        for v in VARIANTS:
            err = predict(c, v) - actual
            row[v] = {g: _stats(err[m]) for g, m in masks.items()}
            for g, m in masks.items():
                pooled[v][g].append(err[m])
        per_contest.append(row)
    overall = {v: {g: _stats(np.concatenate(pooled[v][g])) for g in GROUPS} for v in VARIANTS}
    per_contest_mae = {
        v: float(np.mean([r[v]["established"]["mae"] for r in per_contest])) for v in VARIANTS
    }
    results = {
        "format": 1,
        "snapshot": manifest.get("version"),
        "crawl_date": manifest.get("crawl_date"),
        "n_contests": len(contests),
        "participants": int(sum(r["n"] for r in per_contest)),
        "overall": overall,
        "mean_per_contest_mae_established": per_contest_mae,
        "contests": per_contest,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / RESULTS_FILE).write_text(json.dumps(results, indent=2) + "\n", "utf-8")
    (reports_dir / REPORT_FILE).write_text(render(results), "utf-8")
    return results


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def render(r: dict[str, Any]) -> str:
    o = r["overall"]
    est, new, first = (o["first_timers_out"][g] for g in GROUPS)
    pub = o["published"]["established"]
    L: list[str] = []
    a = L.append
    a("# Codeforces rating formula validation")
    a("")
    a(
        "Generated by `make rating-eval` (`ml/src/cpcoach_ml/evaluate/rating_formula.py`); the "
        "formula is `packages/core/src/cpcoach_core/rating.py` (PLAN.md §5.8)."
    )
    a("")
    a("## Headline")
    a("")
    a(
        f"- **Established participants** (>= 6 prior rated contests), {r['n_contests']} most "
        f"recent rated contests, {est['n']:,} rating changes: **MAE {est['mae']:.2f}**, median "
        f"absolute error {est['median_ae']:.0f}, **{_pct(est['exact'])} exact**, "
        f"{_pct(est['within_2'])} within ±2 rating points."
    )
    a(
        f"- New-system accounts with 1-5 prior contests (handled with the hidden offset and the "
        f"per-contest bonus): MAE {new['mae']:.2f}, {_pct(new['exact'])} exact ({new['n']:,})."
    )
    a(
        f"- First rated contest: MAE {first['mae']:.2f}, {_pct(first['exact'])} exact "
        f"({first['n']:,})."
    )
    a(
        f"- The published algorithm with **every** participant in the pool does much worse on "
        f"established participants: MAE {pub['mae']:.2f}, {_pct(pub['exact'])} exact."
    )
    a("")
    a("## Method")
    a("")
    a(
        "- Input per contest: every rated participant's old rating and standings rank from the "
        "crawled `contest.ratingChanges` (snapshot "
        f"`{r['snapshot']}`, crawl date {r['crawl_date']}); output: the change, compared with "
        "the published `newRating - oldRating`."
    )
    a(
        "- The formula is Mike Mirzayanov's published `CodeforcesRatingCalculator`: Elo seeds, "
        "the geometric mean of seed and rank, a binary search for the needed rating, half the "
        "difference (integer arithmetic), then the sum-zero and top-`4·sqrt(n)` adjustments."
    )
    a(
        "- **Which participants count.** PLAN.md §5.8 allows excluding or separately handling "
        "participants with fewer than 6 rated contests. Here they are **handled, and reported "
        "separately**: the headline is the established group; new-system accounts (first change "
        "from a displayed 0, post-2020) are computed at their effective rating (displayed + "
        "1400/900/550/300/150/50 hidden offset after 0-5 contests) and their displayed change "
        "adds that contest's bonus (+500/+350/+250/+150/+100/+50)."
    )
    a(
        "- **First-time participants are rated separately** (`first_timers_out_of_pool`): "
        "everyone else is rated in a pool *without* them, and they are rated among all "
        "participants. This rule is *not* in the published code; it was found empirically on "
        "these contests: with one all-in pool (`published` below) every established "
        "participant's change is over-predicted, increasingly towards worse places, by a "
        "median of +7 to +28 points in large Div. 2/3/4 rounds, while first-timers' own changes "
        "are reproduced well only with the all-in pool. The what-if table uses this rule."
    )
    a("")
    a("## Overall")
    a("")
    a("| Variant | Group | Changes | MAE | Median AE | Exact | Within ±2 | Median error |")
    a("|---|---|---:|---:|---:|---:|---:|---:|")
    for v in VARIANTS:
        for g in GROUPS:
            s = o[v][g]
            a(
                f"| {v} | {g} | {s['n']:,} | {s['mae']:.2f} | {s['median_ae']:.0f} | "
                f"{_pct(s['exact'])} | {_pct(s['within_2'])} | {s['bias']:+.0f} |"
            )
    a("")
    a(
        f"Mean of the per-contest MAE (established): "
        f"{r['mean_per_contest_mae_established']['first_timers_out']:.2f} "
        f"(`first_timers_out`) vs {r['mean_per_contest_mae_established']['published']:.2f} "
        "(`published`)."
    )
    a("")
    a("## Per contest (`first_timers_out`)")
    a("")
    a("| Contest | Name | Participants | Established MAE | Exact | Median error | "
      "New 1-5 MAE | First MAE |")  # fmt: skip
    a("|---:|---|---:|---:|---:|---:|---:|---:|")
    for c in r["contests"]:
        e = c["first_timers_out"]
        a(
            f"| {c['contest_id']} | {c['name']} | {c['n']:,} | {e['established']['mae']:.2f} | "
            f"{_pct(e['established']['exact'])} | {e['established']['bias']:+.0f} | "
            f"{e['new_1_5']['mae']:.2f} | {e['first']['mae']:.2f} |"
        )
    a("")
    a("## Caveats")
    a("")
    a(
        "- Codeforces does not publish its current production code; the residual errors are "
        "concentrated in a few contests where *every* group is shifted by a similar positive "
        "median (see the table). Likely causes, not verified from public data: standings "
        "changed after the rating update (e.g. removed participants who still counted in the "
        "pool), or contest-specific pool rules."
    )
    a(
        "- Prior-contest counts come from the crawl (every rated contest since 2019). An old "
        "account returning after a break that began before 2019 therefore counts as a "
        "first-timer here, and that matches the published changes better than treating it as "
        "established; rules based on the time since the last rated contest (> 90, 180 or 365 "
        "days) were tried and match worse than the first-contest rule."
    )
    a(
        "- The what-if table (`GET /handles/{h}/whatif`) uses this formula on the participant "
        "pool of the most recent rated contest of the same division, with the pool assumed to "
        "finish in rating order; it is an estimate, and the UI labels it as one."
    )
    a("")
    return "\n".join(L)


# --------------------------------------------------------------------------- test fixture
async def fetch_rating_changes(contest_id: int) -> list[dict[str, Any]]:
    """One ``contest.ratingChanges`` call through ``cpcoach_cf_client`` (raw result)."""
    from cpcoach_cf_client import CodeforcesClient

    async with CodeforcesClient(read_timeout=120) as client:
        result: list[dict[str, Any]] = await client.call_raw(
            "contest.ratingChanges", {"contestId": str(contest_id)}
        )
    return result


def write_fixture(
    result: list[dict[str, Any]], contest_id: int, snapshot_dir: Path, out_dir: Path
) -> list[Path]:
    """Fixture for ``packages/core/tests/fixtures/cf/``: the response as Codeforces returns it
    (gzip), plus a sidecar with what a single contest cannot tell, from the crawl: every
    participant's prior rated contests (since 2019) and whether it is a new-system account."""
    import gzip

    handles = {row["handle"] for row in result}
    rc = (
        pl.scan_parquet(snapshot_dir / "rating_changes.parquet")
        .sort("handle", "rated_at", "contest_id")
        .with_columns(
            pl.int_range(pl.len()).over("handle").alias("prior"),
            (pl.col("old_rating").first().over("handle") == 0).alias("new_account"),
        )
        .filter(pl.col("contest_id") == contest_id)
        .collect()
    )
    info = {
        h: {"prior": int(p), "new_account": bool(n)}
        for h, p, n in zip(
            rc["handle"].to_list(), rc["prior"].to_list(), rc["new_account"].to_list(), strict=True
        )
        if h in handles
    }
    if set(info) != handles:
        raise ValueError("the crawl does not hold this contest's participants")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = out_dir / f"contest.ratingChanges.{contest_id}.json.gz"
    body = json.dumps({"status": "OK", "result": result}, separators=(",", ":"))
    raw.write_bytes(gzip.compress(body.encode(), mtime=0))
    side = out_dir / f"contest.ratingChanges.{contest_id}.participants.json"
    side.write_text(
        json.dumps(
            {
                "description": "Per participant, from the training crawl (snapshot "
                f"{read_manifest(snapshot_dir).get('version')}): rated contests before this "
                "one since 2019 (`prior`) and whether the account is a new-system account "
                "(first change from a displayed 0).",
                "participants": dict(sorted(info.items())),
            },
            separators=(",", ":"),
        )
        + "\n",
        "utf-8",
    )
    return [raw, side]
