"""``make skill-eval``: tune the skill model on validation, evaluate once on test, write reports.

Outputs (``ml/reports/``, committed):

* ``skill_params.json``: the tuned globals of every variant (``full`` is what the export,
  task 27, ships as ``skill.json``), the snapshot, splits and validation scores;
* ``skill.md``: test metrics with 95% user-bootstrap CIs, paired differences, per-tag lift,
  per-context and per-rating-band slices, fit timings;
* ``figures/skill_calibration.png``, ``figures/skill_tag_lift.png``.
"""

from __future__ import annotations

import json
import logging
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from cpcoach_core.problems import TAGS, ProblemCatalog
from cpcoach_core.skill import CONTEXTS, SkillParams, fit_skill

from ..dataset.load import iter_users, load_catalog, read_manifest
from ..splits import Splits
from .config import SkillEvalConfig, SplitsConfig
from .skill import (
    VARIANTS,
    Evaluator,
    Predictions,
    TuneResult,
    UserObs,
    bootstrap_users,
    calibration_bins,
    log_loss,
    metric_summary,
    prepare_users,
    tune_variant,
    variant_base,
)

logger = logging.getLogger(__name__)

PARAMS_FILE = "skill_params.json"
REPORT_FILE = "skill.md"
FIG_CALIBRATION = "figures/skill_calibration.png"
FIG_TAG_LIFT = "figures/skill_tag_lift.png"
RATING_BANDS = ((None, 1200), (1200, 1600), (1600, 1900), (1900, 2100), (2100, 2400), (2400, None))
MIN_TAG_TARGETS = 300  # per-tag rows below this are too noisy to show


@dataclass
class SkillEvalResult:
    params: dict[str, SkillParams]
    test_metrics: dict[str, dict[str, float]]
    report_path: Path
    params_path: Path


def run_skill_eval(
    snapshot_dir: Path, cfg: SkillEvalConfig, splits_cfg: SplitsConfig
) -> SkillEvalResult:
    manifest = read_manifest(snapshot_dir)
    splits = splits_cfg.splits(int(manifest["crawl_date_ts"]))
    logger.info("splits", extra={k: str(v) for k, v in splits.to_json().items()})

    t0 = time.perf_counter()
    catalog = load_catalog(snapshot_dir)
    users = prepare_users(iter_users(snapshot_dir), catalog)
    logger.info(
        "users prepared",
        extra={
            "users": len(users),
            "rated_attempts": sum(len(u.t) for u in users),
            "seconds": round(time.perf_counter() - t0, 1),
        },
    )
    val_anchors = splits.validation.anchors(cfg.anchor_step_days)
    test_anchors = splits.test.anchors(cfg.anchor_step_days)

    tuned: dict[str, TuneResult] = {}
    test: dict[str, Predictions] = {}
    with Evaluator(
        users, catalog.tags, window_days=cfg.label_window_days, workers=cfg.workers
    ) as ev:
        for variant in VARIANTS:
            start = variant_base(variant, cfg.unrated_mean, cfg.unrated_sd)
            tuned[variant] = tune_variant(
                variant,
                lambda p: ev.predict(val_anchors, p),
                grid_tau=cfg.grid_tau,
                grid_h=cfg.grid_h_days,
                grid_tau_global=cfg.grid_tau_global,
                rounds=cfg.rounds,
                start=start,
            )
            logger.info(
                "tuned",
                extra={
                    "variant": variant,
                    "val_log_loss": round(tuned[variant].val_log_loss, 5),
                    **{k: str(v) for k, v in tuned[variant].params.to_dict().items()},
                },
            )
        # Test is used once, with the frozen validation-tuned parameters.
        for variant in VARIANTS:
            test[variant] = ev.predict(test_anchors, tuned[variant].params)

    timing = fit_timings(users, catalog, test_anchors, tuned["full"].params)
    metrics, cis, diffs = test_metrics(test, tuned, cfg)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    (cfg.reports_dir / "figures").mkdir(exist_ok=True)

    params_path = cfg.reports_dir / PARAMS_FILE
    params_path.write_text(
        json.dumps(params_document(manifest, splits, cfg, tuned, metrics), indent=2) + "\n",
        "utf-8",
    )
    plot_calibration(test, tuned, cfg.reports_dir / FIG_CALIBRATION)
    tag_rows = tag_lift(test, tuned, catalog)
    plot_tag_lift(tag_rows, cfg.reports_dir / FIG_TAG_LIFT)
    report_path = cfg.reports_dir / REPORT_FILE
    report_path.write_text(
        render_report(
            manifest=manifest,
            splits=splits,
            cfg=cfg,
            users=users,
            val_anchors=val_anchors,
            test_anchors=test_anchors,
            tuned=tuned,
            test=test,
            metrics=metrics,
            cis=cis,
            diffs=diffs,
            tag_rows=tag_rows,
            timing=timing,
        ),
        "utf-8",
    )
    return SkillEvalResult(
        params={k: v.params for k, v in tuned.items()},
        test_metrics=metrics,
        report_path=report_path,
        params_path=params_path,
    )


# --------------------------------------------------------------------------- numbers
def test_metrics(
    test: dict[str, Predictions], tuned: dict[str, TuneResult], cfg: SkillEvalConfig
) -> tuple[
    dict[str, dict[str, float]],
    dict[str, dict[str, tuple[float, float]]],
    dict[str, dict[str, tuple[float, float, float]]],
]:
    """Point metrics, user-bootstrap CIs, and paired (full - baseline) differences."""
    ref = test["full"]
    for v in VARIANTS:  # same targets for every variant (predictions differ, rows do not)
        assert np.array_equal(test[v].user, ref.user) and np.array_equal(test[v].row, ref.row)
    y = ref.y
    logits = {v: test[v].logits(tuned[v].params.b_ctx) for v in VARIANTS}
    metrics = {v: metric_summary(y, logits[v]) for v in VARIANTS}

    def stat(idx: npt.NDArray[np.int64]) -> dict[str, float]:
        out: dict[str, float] = {}
        per = {v: metric_summary(y[idx], logits[v][idx]) for v in VARIANTS}
        for v in VARIANTS:
            for m in ("log_loss", "auc", "brier"):
                out[f"{v}.{m}"] = per[v][m]
                if v != "full":
                    out[f"diff.{v}.{m}"] = per["full"][m] - per[v][m]
        return out

    boot = bootstrap_users(ref.user, stat, resamples=cfg.bootstrap_resamples, seed=cfg.seed)
    cis = {v: {m: boot[f"{v}.{m}"] for m in ("log_loss", "auc", "brier")} for v in VARIANTS}
    diffs = {
        v: {
            m: (metrics["full"][m] - metrics[v][m], *boot[f"diff.{v}.{m}"])
            for m in ("log_loss", "auc", "brier")
        }
        for v in VARIANTS
        if v != "full"
    }
    return metrics, cis, diffs


def tag_lift(
    test: dict[str, Predictions], tuned: dict[str, TuneResult], catalog: ProblemCatalog[str]
) -> list[dict[str, Any]]:
    """Per tag (targets whose problem has the tag): log loss of full vs the baselines."""
    ref = test["full"]
    tags = catalog.tags[ref.row]
    logits = {v: test[v].logits(tuned[v].params.b_ctx) for v in VARIANTS}
    rows: list[dict[str, Any]] = []
    for j, tag in enumerate(TAGS):
        m = tags[:, j]
        n = int(m.sum())
        if n < MIN_TAG_TARGETS:
            continue
        ll = {v: log_loss(ref.y[m], logits[v][m]) for v in VARIANTS}
        rows.append(
            {
                "tag": tag,
                "n": n,
                "solve_rate": float(ref.y[m].mean()),
                **{f"ll_{v}": ll[v] for v in VARIANTS},
                "lift_vs_rating": ll["rating_only"] - ll["full"],
                "lift_vs_global": ll["global_only"] - ll["full"],
            }
        )
    rows.sort(key=lambda r: -float(r["lift_vs_rating"]))
    return rows


def slice_table(
    test: dict[str, Predictions],
    tuned: dict[str, TuneResult],
    masks: list[tuple[str, npt.NDArray[np.bool_]]],
) -> list[str]:
    ref = test["full"]
    lines = [
        "| Slice | Targets | Solve rate | Log loss full | Log loss rating-only | AUC full "
        "| AUC rating-only |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in masks:
        if m.sum() < 50:
            continue
        full = metric_summary(ref.y[m], test["full"].logits(tuned["full"].params.b_ctx)[m])
        elo = metric_summary(
            ref.y[m], test["rating_only"].logits(tuned["rating_only"].params.b_ctx)[m]
        )
        lines.append(
            f"| {name} | {int(m.sum()):,} | {full['base_rate']:.3f} | {full['log_loss']:.4f} "
            f"| {elo['log_loss']:.4f} | {full['auc']:.4f} | {elo['auc']:.4f} |"
        )
    return lines


def fit_timings(
    users: list[UserObs], catalog: ProblemCatalog[str], anchors: list[int], params: SkillParams
) -> dict[str, float]:
    """Single-process wall time of ``fit_skill`` per (user, test anchor) with >= 1 attempt."""
    times: list[float] = []
    sizes: list[int] = []
    for u in users:
        full = u.observations(catalog.tags)
        for anchor in anchors[:: max(1, len(anchors) // 2)]:
            hist = full.as_of(anchor)
            rating = u.history.rating_at(anchor)
            t0 = time.perf_counter()
            fit_skill(hist, as_of=anchor, rating=rating, params=params)
            times.append(time.perf_counter() - t0)
            sizes.append(len(hist))
    ms = np.array(times) * 1000
    return {
        "fits": float(len(ms)),
        "median_ms": float(np.median(ms)),
        "p95_ms": float(np.percentile(ms, 95)),
        "max_ms": float(ms.max()),
        "median_attempts": float(np.median(sizes)),
        "max_attempts": float(max(sizes)),
    }


def params_document(
    manifest: dict[str, Any],
    splits: Splits,
    cfg: SkillEvalConfig,
    tuned: dict[str, TuneResult],
    metrics: dict[str, dict[str, float]],
) -> dict[str, Any]:
    return {
        "format": 1,
        "description": (
            "Validation-tuned globals of the per-tag skill model (cpcoach_core.skill). "
            "'params' is what the export ships as skill.json; 'variants' are the baselines."
        ),
        "snapshot": manifest["version"],
        "crawl_date": manifest["crawl_date"],
        "splits": splits.to_json(),
        "label_window_days": cfg.label_window_days,
        "anchor_step_days": cfg.anchor_step_days,
        "params": tuned["full"].params.to_dict(),
        "validation_log_loss": round(tuned["full"].val_log_loss, 6),
        "test": {k: round(v, 6) for k, v in metrics["full"].items()},
        "variants": {
            v: {
                "params": tuned[v].params.to_dict(),
                "validation_log_loss": round(tuned[v].val_log_loss, 6),
                "test": {k: round(x, 6) for k, x in metrics[v].items()},
            }
            for v in VARIANTS
        },
    }


# --------------------------------------------------------------------------- figures
# Reference palette (dataviz skill, light mode): categorical slots 1-3 (validated all-pairs),
# text inks and a recessive grid.
SERIES = {"full": "#257de0", "rating_only": "#f47230", "no_recency": "#00b894"}
LABELS = {
    "full": "Per-tag IRT (full)",
    "no_recency": "No recency weighting",
    "global_only": "Global offset only",
    "rating_only": "Rating-only Elo",
}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"


def _style(ax: Any) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_calibration(
    test: dict[str, Predictions], tuned: dict[str, TuneResult], path: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, hx) = plt.subplots(
        2, 1, figsize=(6.4, 7.2), gridspec_kw={"height_ratios": [3, 1.2]}, sharex=True
    )
    ax.plot([0, 1], [0, 1], color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.text(0.62, 0.55, "perfect calibration", color=TEXT_2, fontsize=8, rotation=38)
    edges = np.linspace(0, 1, 11)
    for v, color in SERIES.items():
        bins = calibration_bins(test[v].y, test[v].logits(tuned[v].params.b_ctx))
        xs = [b["mean_pred"] for b in bins]
        ys = [b["observed"] for b in bins]
        ax.plot(
            xs,
            ys,
            color=color,
            linewidth=2,
            marker="o",
            markersize=5,
            label=LABELS[v],
            markeredgecolor="white",
            markeredgewidth=1.5,
            zorder=3,
        )
    ax.set_ylabel("Observed solve rate", color=TEXT, fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Skill model calibration on the test period", color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="upper left")
    _style(ax)

    p = 1 / (1 + np.exp(-test["full"].logits(tuned["full"].params.b_ctx)))
    hx.hist(p, bins=edges, color=SERIES["full"], edgecolor="white", linewidth=2)
    hx.set_yscale("log")
    hx.set_xlabel("Predicted P(solve)", color=TEXT, fontsize=10)
    hx.set_ylabel("Targets (log)", color=TEXT, fontsize=10)
    hx.set_title("Predictions of the full model per bin", color=TEXT_2, fontsize=9, loc="left")
    _style(hx)
    fig.tight_layout()
    fig.savefig(path, dpi=140, metadata={"Software": None})
    plt.close(fig)


def plot_tag_lift(rows: list[dict[str, Any]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = sorted(rows, key=lambda r: r["lift_vs_rating"])
    fig, ax = plt.subplots(figsize=(6.4, 0.28 * len(shown) + 1.4))
    y = np.arange(len(shown))
    vals = [r["lift_vs_rating"] for r in shown]
    ax.barh(y, vals, height=0.7, color=SERIES["full"], edgecolor="white", linewidth=2)
    ax.set_yticks(y, [f"{r['tag']} (n={r['n']:,})" for r in shown], fontsize=8, color=TEXT)
    ax.axvline(0, color=TEXT_2, linewidth=1)
    ax.set_xlabel(
        "Log-loss reduction vs rating-only Elo (higher is better)", color=TEXT, fontsize=9
    )
    ax.set_title("Per-tag lift on test targets", color=TEXT, fontsize=11, loc="left")
    _style(ax)
    ax.grid(False, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=140, metadata={"Software": None})
    plt.close(fig)


# --------------------------------------------------------------------------- markdown
def _ci(ci: tuple[float, float], digits: int = 4) -> str:
    return f"[{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]"


def _params_line(p: SkillParams) -> str:
    b = ", ".join(f"{c.value} {x:+.3f}" for c, x in zip(CONTEXTS, p.b_ctx, strict=True))
    h = "∞ (off)" if p.h_days is None else f"{p.h_days:g} d"
    parts = []
    if p.use_tags:
        parts.append(f"τ = {p.tau:g}")
    parts.append(f"h = {h}")
    if p.use_global:
        parts.append(f"τ_global = {p.tau_global:g}")
    parts.append(f"b_ctx: {b}")
    return "; ".join(parts)


def render_report(
    *,
    manifest: dict[str, Any],
    splits: Splits,
    cfg: SkillEvalConfig,
    users: list[UserObs],
    val_anchors: list[int],
    test_anchors: list[int],
    tuned: dict[str, TuneResult],
    test: dict[str, Predictions],
    metrics: dict[str, dict[str, float]],
    cis: dict[str, dict[str, tuple[float, float]]],
    diffs: dict[str, dict[str, tuple[float, float, float]]],
    tag_rows: list[dict[str, Any]],
    timing: dict[str, float],
) -> str:
    ref = test["full"]
    sj = splits.to_json()
    n_users_test = len(np.unique(ref.user))
    unrated = float(np.isnan(ref.rating_at_t).mean())
    full = metrics["full"]
    elo = metrics["rating_only"]
    out: list[str] = []
    w = out.append
    w("# Skill model evaluation (per-tag IRT with shrinkage)\n")
    w(
        "Generated by `make skill-eval` (`ml/src/cpcoach_ml/evaluate/skill_report.py`). "
        "Model: `packages/core/src/cpcoach_core/skill.py` (PLAN.md §5.2).\n"
    )
    w("## Headline (test period, used once)\n")
    w(
        f"- **Log loss {full['log_loss']:.4f}** vs **{elo['log_loss']:.4f}** for rating-only "
        f"Elo (Δ {diffs['rating_only']['log_loss'][0]:+.4f}, paired 95% CI "
        f"{_ci(diffs['rating_only']['log_loss'][1:])}).\n"
        f"- **AUC {full['auc']:.4f}** vs {elo['auc']:.4f} (Δ "
        f"{diffs['rating_only']['auc'][0]:+.4f}, CI {_ci(diffs['rating_only']['auc'][1:])}).\n"
        f"- Per-tag offsets over the global-only model: log loss Δ "
        f"{diffs['global_only']['log_loss'][0]:+.4f} (CI "
        f"{_ci(diffs['global_only']['log_loss'][1:])}); this is the evidence that the tag "
        "skills carry information beyond overall form.\n"
        f"- One user fit: median **{timing['median_ms']:.2f} ms**, p95 "
        f"{timing['p95_ms']:.2f} ms, max {timing['max_ms']:.1f} ms "
        f"({timing['fits']:,.0f} fits; median {timing['median_attempts']:,.0f} attempts, max "
        f"{timing['max_attempts']:,.0f}; single process, {platform.machine()}).\n"
    )
    w("## Data and protocol\n")
    w(
        f"- Snapshot `{manifest['version']}`, crawl date C = {manifest['crawl_date']}; "
        f"{len(users):,} sampled users, {sum(len(u.t) for u in users):,} attempts on rated "
        "problems (unrated problems are excluded, PLAN.md §5.2).\n"
        f"- Time-based splits relative to C with a {sj['purge_days']}-day purge "
        "(`ml/src/cpcoach_ml/splits.py`):\n"
        f"  - validation anchors {sj['validation']['start'][:10]} → "
        f"{sj['validation']['end'][:10]} ({len(val_anchors)} anchors),\n"
        f"  - test anchors {sj['test']['start'][:10]} → {sj['test']['end'][:10]} "
        f"({len(test_anchors)} anchors).\n"
        f"- **Task: next-attempt prediction.** At each anchor T (every "
        f"{cfg.anchor_step_days} days) every user is fit on attempts first submitted ≤ T "
        "(counted as solved only if solved by T) and predicts each attempt on a rated "
        f"problem first submitted in (T, T + {cfg.label_window_days} d]; label = solved "
        "within that window. Problems already solved by T are not targets.\n"
        f"- Test: {len(ref):,} target attempts from {n_users_test:,} users; solve rate "
        f"{full['base_rate']:.3f}; {unrated:.1%} of targets come from users unrated at T.\n"
        "- Hyperparameters were chosen on **validation log loss only** (coordinate search: "
        "context biases → τ x h grid → τ_global, "
        f"{cfg.rounds} rounds); every baseline was tuned the same way. 95% CIs: "
        f"{cfg.bootstrap_resamples:,} bootstrap resamples of users (paired for differences).\n"
    )
    w("## Tuned globals (validation)\n")
    w("| Variant | Validation log loss | Parameters |")
    w("|---|---:|---|")
    for v in VARIANTS:
        w(f"| {LABELS[v]} | {tuned[v].val_log_loss:.4f} | {_params_line(tuned[v].params)} |")
    w(
        f"\nThe full model's globals are saved in `ml/reports/{PARAMS_FILE}` "
        "(`params`), which the export (task 27) ships as `skill.json`.\n"
    )
    w("## Test metrics\n")
    w("| Model | Log loss (95% CI) | AUC (95% CI) | Brier (95% CI) | Mean P̂ |")
    w("|---|---|---|---|---:|")
    for v in VARIANTS:
        m, c = metrics[v], cis[v]
        w(
            f"| {LABELS[v]} | {m['log_loss']:.4f} {_ci(c['log_loss'])} "
            f"| {m['auc']:.4f} {_ci(c['auc'])} | {m['brier']:.4f} {_ci(c['brier'])} "
            f"| {m['mean_pred']:.3f} |"
        )
    w(f"\nObserved solve rate: {full['base_rate']:.3f}.\n")
    w(
        "Paired differences, full minus baseline (negative log loss/Brier and positive AUC "
        "favour the full model):\n"
    )
    w("| Baseline | Δ log loss (95% CI) | Δ AUC (95% CI) | Δ Brier (95% CI) |")
    w("|---|---|---|---|")
    for v, d in diffs.items():
        w(
            f"| {LABELS[v]} | {d['log_loss'][0]:+.4f} {_ci(d['log_loss'][1:])} "
            f"| {d['auc'][0]:+.4f} {_ci(d['auc'][1:])} "
            f"| {d['brier'][0]:+.4f} {_ci(d['brier'][1:])} |"
        )
    w("\n## Calibration\n")
    w(f"![Calibration]({FIG_CALIBRATION})\n")
    w("| Bin (P̂) | Targets | Mean P̂ full | Observed |")
    w("|---|---:|---:|---:|")
    for b in calibration_bins(ref.y, ref.logits(tuned["full"].params.b_ctx)):
        w(
            f"| {b['lo']:.1f}-{b['hi']:.1f} | {int(b['n']):,} | {b['mean_pred']:.3f} "
            f"| {b['observed']:.3f} |"
        )
    w("\n## Per-tag lift\n")
    w(
        f"Targets whose problem carries the tag (a problem counts for each of its tags; "
        f"tags with fewer than {MIN_TAG_TARGETS} test targets are omitted). Positive lift = "
        "lower log loss than the baseline.\n"
    )
    w(f"![Per-tag lift]({FIG_TAG_LIFT})\n")
    w("| Tag | Targets | Solve rate | Log loss full | vs rating-only | vs global-only |")
    w("|---|---:|---:|---:|---:|---:|")
    for r in tag_rows:
        w(
            f"| {r['tag']} | {r['n']:,} | {r['solve_rate']:.3f} | {r['ll_full']:.4f} "
            f"| {r['lift_vs_rating']:+.4f} | {r['lift_vs_global']:+.4f} |"
        )
    w("\n## Slices\n")
    ctx_masks = [(f"context: {c.value}", ref.context == i) for i, c in enumerate(CONTEXTS)]
    band_masks: list[tuple[str, npt.NDArray[np.bool_]]] = [
        ("unrated at T", np.isnan(ref.rating_at_t))
    ]
    rt = ref.rating_at_t
    for lo, hi in RATING_BANDS:
        band = ~np.isnan(rt)
        if lo is not None:
            band &= rt >= lo
        if hi is not None:
            band &= rt < hi
        band_masks.append((f"rating {lo or ''}-{hi or ''}", band))
    out.extend(slice_table(test, tuned, ctx_masks + band_masks))
    w("\n## Caveats\n")
    w(
        "- Targets are attempts the user chose to make (or met in a contest), so most are "
        "solved: this measures *conditional* solve prediction, not which unseen problems a "
        "user could solve.\n"
        "- Problem ratings are Codeforces' current ratings, assigned after each contest; a "
        "problem's rating was not known during its own contest.\n"
        "- Rating histories come from the crawled `contest.ratingChanges` (rated contests "
        "since 2019); new-account (post-2020) displayed ratings are corrected for the hidden "
        "+500/+350/+250/+150/+100/+50 starting bonuses (`core.rating_history`).\n"
        "- 3,000 sampled users, oversampled in 1200-2100; the CIs resample users.\n"
    )
    return "\n".join(out) + "\n"
