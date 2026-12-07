"""``make eval``: the single test evaluation of the pre-declared set (PLAN.md §5.5, task 26).

* Refuses to run unless ``eval.md`` holds the pre-declared protocol block; the block is copied
  verbatim into the regenerated report and its sha256 recorded.
* Refuses to evaluate test a second time for the same snapshot and ranker (sha256) unless
  explicitly told to (``allow_rerun``; the rerun is then recorded in the results).
* Reads the models trained by ``train/ranker.py`` and checks their sha256 against
  ``train_summary.json``.

Outputs (``ml/reports/``, committed): ``eval.md``, ``eval_results.json`` (read by the export
gate, task 27), ``figures/eval_ndcg_by_band.png``, ``figures/eval_feature_importance.png``.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from cpcoach_core.features import FEATURE_NAMES

from ..train.config import RankingConfig
from ..train.queries import N_GRADES, load_meta, load_split
from ..train.ranker import (
    ABLATION,
    ABLATION_FILE,
    FULL,
    RANDOM,
    RANKER_FILE,
    SUMMARY_FILE,
    predict,
    sha256_file,
)
from .ranking import RATING_BANDS, VIEWS, band_name, baseline_scores, evaluate_split

logger = logging.getLogger(__name__)

REPORT_FILE = "eval.md"
RESULTS_FILE = "eval_results.json"
FIG_BANDS = "figures/eval_ndcg_by_band.png"
FIG_IMPORTANCE = "figures/eval_feature_importance.png"
PROTOCOL_START = "<!-- protocol:start -->"
PROTOCOL_END = "<!-- protocol:end -->"
METHODS = ("B1", "B2", "B3", FULL, ABLATION)
TEST_PAIRS = ((FULL, "B3"), (FULL, "B2"), (FULL, "B1"), (FULL, ABLATION))
SLICE_METHODS = ("B1", "B2", "B3", FULL)
SLICE_PAIRS = ((FULL, "B3"), (FULL, "B2"))
HEADLINE_PAIR = f"{FULL}-B3"
GATE_PAIR = f"{FULL}-B2"
GATE_VIEW = "all"
VIEW_TITLES = {
    "all": "all queries",
    "with_positive": "queries with >= 1 positive candidate",
}
TOP_FEATURES = 15
# Categorical slots 1-4 of the dataviz reference palette (validated: CVD + normal vision).
COLORS = {"B1": "#257de0", "B2": "#f47230", "B3": "#00b894", FULL: "#f2a600"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


class EvalError(RuntimeError):
    pass


def read_protocol(report: Path) -> str:
    text = report.read_text("utf-8") if report.exists() else ""
    a, b = text.find(PROTOCOL_START), text.find(PROTOCOL_END)
    if a < 0 or b < a:
        raise EvalError(f"{report} has no pre-declared protocol block; write it before `make eval`")
    return text[a : b + len(PROTOCOL_END)]


def gate(test_eval: dict[str, Any]) -> dict[str, Any]:
    d = test_eval["differences"][GATE_PAIR]["ndcg"]
    return {
        "rule": "paired 95% CI lower bound of LTR - B2 NDCG@10 > 0 (all queries)",
        "passed": bool(d["lo"] > 0),
        "ltr_ndcg": test_eval["methods"][FULL]["ndcg"],
        "b2_ndcg": test_eval["methods"]["B2"]["ndcg"],
        "difference": d,
    }


def run_eval(
    data_dir: Path, models_dir: Path, cfg: RankingConfig, *, allow_rerun: bool = False
) -> dict[str, Any]:
    reports = cfg.reports_dir
    protocol = read_protocol(reports / REPORT_FILE)
    summary: dict[str, Any] = json.loads((models_dir / SUMMARY_FILE).read_text("utf-8"))
    for name in (RANKER_FILE, ABLATION_FILE):
        if sha256_file(models_dir / name) != summary["files"][name]:
            raise EvalError(f"{name} does not match train_summary.json; retrain")
    ranker_sha = summary["files"][RANKER_FILE]
    results_path = reports / RESULTS_FILE
    reruns: list[str] = []
    if results_path.exists():
        prev = json.loads(results_path.read_text("utf-8"))
        same = (
            prev.get("snapshot") == summary["snapshot"]
            and prev.get("files", {}).get(RANKER_FILE) == ranker_sha
        )
        if same and not allow_rerun:
            raise EvalError(
                "test was already evaluated for this snapshot and ranker; the test split is used "
                "once (pass --allow-rerun only for a reporting fix, never to retune)"
            )
        if same:
            reruns = [*prev.get("test_reruns", []), datetime.now(UTC).isoformat()]
            logger.warning("re-running the test evaluation (recorded in eval_results.json)")

    meta = load_meta(data_dir)
    test = load_split(data_dir, "test")
    cols_full = list(range(len(FEATURE_NAMES)))
    cols_abl = [FEATURE_NAMES.index(f) for f in summary["feature_names"][ABLATION]]
    scores = {
        **baseline_scores(test),
        FULL: predict(lgb.Booster(model_file=str(models_dir / RANKER_FILE)), test, cols_full),
        ABLATION: predict(lgb.Booster(model_file=str(models_dir / ABLATION_FILE)), test, cols_abl),
    }
    overall = {
        v: evaluate_split(
            test,
            scores,
            k=cfg.k,
            resamples=cfg.bootstrap_resamples,
            seed=cfg.seed,
            pairs=TEST_PAIRS,
            slices=False,
            view=v,
        )
        for v in VIEWS
    }
    sliced = {
        v: evaluate_split(
            test,
            {m: scores[m] for m in SLICE_METHODS},
            k=cfg.k,
            resamples=cfg.bootstrap_resamples,
            seed=cfg.seed,
            pairs=SLICE_PAIRS,
            slices=True,
            view=v,
        )["slices"]
        for v in VIEWS
    }
    results: dict[str, Any] = {
        "format": 1,
        "snapshot": summary["snapshot"],
        "crawl_date": meta["crawl_date"],
        "splits": meta["splits"],
        "evaluated_at": datetime.now(UTC).isoformat(),
        "test_reruns": reruns,
        "protocol_sha256": hashlib.sha256(protocol.encode()).hexdigest(),
        "k": cfg.k,
        "bootstrap_resamples": cfg.bootstrap_resamples,
        "dataset": meta["splits_summary"],
        "params": summary["params"],
        "grid": summary["grid"],
        "selected": summary["selected"],
        "ablation": summary["ablation"],
        "train_seconds": summary["train_seconds"],
        "lightgbm_version": summary["lightgbm_version"],
        "feature_importance_gain": summary["feature_importance_gain"],
        "validation": {
            v: {k: x for k, x in e.items() if k != "slices"}
            for v, e in summary["validation"].items()
        },
        "test": overall,
        "test_slices": sliced,
        "gate": gate(overall[GATE_VIEW]),
        "files": summary["files"],
    }
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "figures").mkdir(exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2) + "\n", "utf-8")
    plot_bands(sliced[GATE_VIEW], reports / FIG_BANDS)
    plot_importance(results["feature_importance_gain"], reports / FIG_IMPORTANCE)
    (reports / REPORT_FILE).write_text(render_report(protocol, results), "utf-8")
    return results


def rerender(reports: Path) -> None:
    """Redraw figures and ``eval.md`` from the saved ``eval_results.json`` (no test read)."""
    results: dict[str, Any] = json.loads((reports / RESULTS_FILE).read_text("utf-8"))
    protocol = read_protocol(reports / REPORT_FILE)
    if hashlib.sha256(protocol.encode()).hexdigest() != results["protocol_sha256"]:
        raise EvalError("the protocol block changed since the test evaluation")
    plot_bands(results["test_slices"][GATE_VIEW], reports / FIG_BANDS)
    plot_importance(results["feature_importance_gain"], reports / FIG_IMPORTANCE)
    (reports / REPORT_FILE).write_text(render_report(protocol, results), "utf-8")


def summary_fields(r: dict[str, Any]) -> dict[str, Any]:
    """Key-value log fields of a finished evaluation (all-queries view)."""
    t = r["test"][GATE_VIEW]
    head = t["differences"][HEADLINE_PAIR]["ndcg"]
    g = r["gate"]
    return {
        **{f"test_ndcg_{m}": round(e["ndcg"]["mean"], 4) for m, e in t["methods"].items()},
        "ltr_minus_b3": round(head["mean"], 4),
        "ltr_minus_b3_ci_lo": round(head["lo"], 4),
        "gate_passed": g["passed"],
        "ltr_minus_b2": round(g["difference"]["mean"], 4),
        "ltr_minus_b2_ci_lo": round(g["difference"]["lo"], 4),
    }


# --------------------------------------------------------------------------- figures
def _style_axes(ax: Any) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.set_axisbelow(True)


def plot_bands(sliced: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bands = list(sliced)
    x = np.arange(len(bands))
    width = 0.2
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    for i, m in enumerate(SLICE_METHODS):
        est = [sliced[b]["methods"][m]["ndcg"] for b in bands]
        mean = np.array([e["mean"] for e in est])
        err = np.array([[e["mean"] - e["lo"] for e in est], [e["hi"] - e["mean"] for e in est]])
        ax.bar(
            x + (i - 1.5) * (width + 0.01),
            mean,
            width,
            color=COLORS[m],
            label=m,
            edgecolor="white",
            linewidth=1,
        )
        ax.errorbar(
            x + (i - 1.5) * (width + 0.01), mean, yerr=err, fmt="none", ecolor=TEXT, lw=1, capsize=2
        )
    labels = [f"{b}\n(n={sliced[b]['queries']:,})" for b in bands]
    ax.set_xticks(x, labels)
    ax.set_xlabel("R_u at T (rating band)", color=TEXT_2, fontsize=9)
    ax.set_ylabel("Test NDCG@10", color=TEXT_2, fontsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    _style_axes(ax)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)  # headroom for the legend above the CIs
    ax.legend(frameon=False, fontsize=9, ncols=4, loc="upper right")
    ax.set_title(
        "Test NDCG@10 by rating band, all queries (95% user-bootstrap CIs)", color=TEXT, fontsize=10
    )
    fig.tight_layout()
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)


def plot_importance(importance: dict[str, float], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    total = sum(importance.values()) or 1.0
    top = sorted(importance.items(), key=lambda kv: -kv[1])[:TOP_FEATURES]
    names = [n for n, _ in top][::-1]
    share = [100 * v / total for _, v in top][::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    ax.barh(names, share, color=COLORS[FULL], height=0.7, edgecolor="white", linewidth=1)
    for y, v in enumerate(share):
        ax.text(v + 0.3, y, f"{v:.1f}%", va="center", fontsize=8, color=TEXT_2)
    ax.set_xlabel("Share of total split gain (%)", color=TEXT_2, fontsize=9)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    _style_axes(ax)
    ax.set_title(f"LTR feature importance (gain), top {TOP_FEATURES}", color=TEXT, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)


# --------------------------------------------------------------------------- report
def _ci(e: dict[str, float], signed: bool = False) -> str:
    f = "{:+.4f}" if signed else "{:.4f}"
    return f"{f.format(e['mean'])} [{f.format(e['lo'])}, {f.format(e['hi'])}]"


def _n(x: float | int) -> str:
    return f"{int(x):,}"


def _methods_table(L: list[str], e: dict[str, Any], k: int, methods: tuple[str, ...]) -> None:
    L.append(f"| Method | NDCG@{k} (95% CI) | Recall@{k} (95% CI) |")
    L.append("|---|---|---|")
    for m in methods:
        if m in e["methods"]:
            me = e["methods"][m]
            L.append(f"| {m} | {_ci(me['ndcg'])} | {_ci(me['recall'])} |")
    L.append("")


def _diff_table(L: list[str], e: dict[str, Any], k: int) -> None:
    L.append(f"| Paired difference | Δ NDCG@{k} (95% CI) | Δ Recall@{k} (95% CI) |")
    L.append("|---|---|---|")
    for a, b in TEST_PAIRS:
        dd = e["differences"][f"{a}-{b}"]
        name = f"{a} - {b}" + (" (headline)" if f"{a}-{b}" == HEADLINE_PAIR else "")
        L.append(f"| {name} | {_ci(dd['ndcg'], True)} | {_ci(dd['recall'], True)} |")
    L.append("")


def _slices_table(L: list[str], sliced: dict[str, Any], k: int) -> None:
    head = " | ".join(f"{m} NDCG@{k}" for m in SLICE_METHODS)
    diffs = " | ".join(f"{a} - {b} Δ NDCG@{k}" for a, b in SLICE_PAIRS)
    rec = " | ".join(f"{m} Recall@{k}" for m in SLICE_METHODS)
    L.append(f"| Band | Queries | {head} | {diffs} | {rec} |")
    L.append("|---|---:|" + "---|" * (2 * len(SLICE_METHODS) + len(SLICE_PAIRS)))
    for lo, hi in RATING_BANDS:
        name = band_name(lo, hi)
        sl = sliced.get(name)
        if sl is None:
            continue
        me = sl["methods"]
        cells = [_ci(me[m]["ndcg"]) for m in SLICE_METHODS]
        cells += [_ci(sl["differences"][f"{a}-{b}"]["ndcg"], True) for a, b in SLICE_PAIRS]
        cells += [_ci(me[m]["recall"]) for m in SLICE_METHODS]
        L.append(f"| {name} | {_n(sl['queries'])} | " + " | ".join(cells) + " |")
    L.append("")


def render_report(protocol: str, r: dict[str, Any]) -> str:
    g, k = r["gate"], r["k"]
    t_all, t_pos = r["test"]["all"], r["test"]["with_positive"]
    head = t_all["differences"][HEADLINE_PAIR]
    head_pos = t_pos["differences"][HEADLINE_PAIR]
    L: list[str] = []
    a = L.append
    a("# Recommender evaluation (LightGBM lambdarank vs baselines)")
    a("")
    a(
        "Generated by `make eval` (`ml/src/cpcoach_ml/evaluate/ranking_report.py`) from the "
        "models trained by `make train`. Numbers are in `eval_results.json`."
    )
    a("")
    a("## Headline (test, evaluated once)")
    a("")
    me = t_all["methods"]
    a(
        f"- **LTR vs B3 (contest recency, the strong baseline):** Δ NDCG@{k} = "
        f"{_ci(head['ndcg'], True)} over all queries; {_ci(head_pos['ndcg'], True)} over queries "
        f"with >= 1 positive candidate (paired 95% CIs)."
    )
    a(
        f"- NDCG@{k} (all queries): LTR {_ci(me[FULL]['ndcg'])}, B3 {_ci(me['B3']['ndcg'])}, "
        f"B2 {_ci(me['B2']['ndcg'])}, B1 {_ci(me['B1']['ndcg'])}."
    )
    a(
        f"- Recall@{k} (all queries): LTR {_ci(me[FULL]['recall'])}, B3 "
        f"{_ci(me['B3']['recall'])}, B2 {_ci(me['B2']['recall'])}, B1 {_ci(me['B1']['recall'])}."
    )
    verdict = "**PASSED**" if g["passed"] else "**FAILED**"
    vm = r["validation"]["all"]["methods"]
    a(
        f"- Shipping gate {verdict}: LTR - B2 NDCG@{k} = {_ci(g['difference'], True)} (lower bound "
        f"must be > 0). B2 is the product fallback but a weak baseline (validation NDCG@{k} "
        f"{vm['B2']['ndcg']['mean']:.4f} vs {vm[RANDOM]['ndcg']['mean']:.4f} for a random order "
        f"and {vm['B3']['ndcg']['mean']:.4f} for B3), so passing it is a low bar; the meaningful "
        "result is the one vs B3."
    )
    abl = t_all["differences"][f"{FULL}-{ABLATION}"]
    a(f"- Skill-feature ablation: LTR - LTR-no-skill NDCG@{k} = {_ci(abl['ndcg'], True)}.")
    a(
        f"- Candidate recall (test): {_ci(t_all['candidate_recall'])}; "
        f"{100 * t_pos['share_of_split']:.1f}% of test queries have >= 1 positive candidate."
    )
    if not g["passed"]:
        a(
            "- **The gate failed, so the API serves B2 as the default** (PLAN.md §5.5); "
            "`ranker.txt` is not exported and the model card says so."
        )
    a("")
    a(protocol)
    a("")

    # ---- data
    a("## Queries and labels")
    a("")
    a(f"Snapshot `{r['snapshot']}`, crawl date C = {r['crawl_date']}.")
    a("")
    a("| Split | Anchor window | User-months | Eligible | Queries | Users | Candidates/query | "
      ">= 1 positive candidate | Unrated at T |")  # fmt: skip
    a("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for s in ("train", "validation", "test"):
        ds, w = r["dataset"][s], r["splits"][s]
        with_pos = ds["queries"] - ds["queries_without_positive_candidate"]
        a(
            f"| {s} | {w['start'][:10]} -> {w['end'][:10]} | {_n(ds['user_months_considered'])} "
            f"| {_n(ds['eligible'])} | {_n(ds['queries'])} | {_n(ds['users'])} "
            f"| {ds['mean_candidates']:.1f} | {_n(with_pos)} "
            f"({100 * with_pos / max(ds['queries'], 1):.1f}%) | {_n(ds['unrated_at_t'])} |"
        )
    a("")
    a("Graded positives (all, including those outside the candidates) and candidate labels:")
    a("")
    a("| Split | Positives | Grade 1 | Grade 2 | Grade 3 | In candidates | Candidate recall "
      "(pooled) | From contests after T | Candidate rows: 0 / 1 / 2 / 3 |")  # fmt: skip
    a("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for s in ("train", "validation", "test"):
        ds = r["dataset"][s]
        pg, cl = ds["positive_grades"], ds["candidate_labels"]
        tot = max(ds["positives"], 1)
        a(
            f"| {s} | {_n(ds['positives'])} "
            + " ".join(f"| {_n(pg[str(x)])} ({100 * pg[str(x)] / tot:.0f}%)" for x in (1, 2, 3))
            + f" | {_n(ds['positives_in_candidates'])} | {ds['candidate_recall_pooled']:.3f} "
            f"| {_n(ds['positives_from_later_contests'])} | "
            + " / ".join(_n(cl[str(x)]) for x in range(N_GRADES))
            + " |"
        )
    a("")
    a(
        "Positives from contests that started after T can never be candidates (the problem did "
        "not exist at T), which caps candidate recall. Grade 3 includes every solve after a "
        "wrong submission, which is why it is the most common grade."
    )
    a("")

    # ---- validation
    a("## Tuning (validation only)")
    a("")
    a(f"| Grid point | Best iteration | Validation NDCG@{k} | Validation Recall@{k} | Seconds |")
    a("|---|---:|---:|---:|---:|")
    for gp in r["grid"]:
        p = ", ".join(f"{kk}={vv}" for kk, vv in gp["params"].items())
        mark = " **(selected)**" if gp["params"] == r["selected"]["params"] else ""
        a(
            f"| {p}{mark} | {gp['best_iteration']} | {gp['val_ndcg']:.4f} | "
            f"{gp['val_recall']:.4f} | {gp['seconds']:.0f} |"
        )
    a("")
    for v in VIEWS:
        a(f"Validation, {VIEW_TITLES[v]}:")
        a("")
        _methods_table(L, r["validation"][v], k, (*METHODS, RANDOM))
    a(
        "`Random` is the expected score of a uniformly random order of the candidates "
        "(validation only, for reference)."
    )
    a("")
    ts = r["train_seconds"]
    a(
        f"Training time: selected model {ts['selected_model']:.0f} s, whole grid "
        f"{ts['grid_total']:.0f} s, ablation {r['ablation']['seconds']:.0f} s (LightGBM "
        f"{r['lightgbm_version']}, {r['params'].get('num_threads', 'default')} threads)."
    )
    a("")

    # ---- test
    a("## Test results (pre-declared set, evaluated once)")
    a("")
    for v in VIEWS:
        e = r["test"][v]
        a(f"### Test, {VIEW_TITLES[v]}")
        a("")
        a(
            f"{_n(e['queries'])} queries from {_n(e['users'])} users "
            f"({100 * e['share_of_split']:.1f}% of the test queries)."
        )
        a("")
        _methods_table(L, e, k, METHODS)
        _diff_table(L, e, k)
        a(f"Candidate recall (mean over these queries): {_ci(e['candidate_recall'])}.")
        a("")
    a("### Rating-band slices (R_u at T)")
    a("")
    a("![NDCG@10 by rating band](figures/eval_ndcg_by_band.png)")
    a("")
    for v in VIEWS:
        a(f"{VIEW_TITLES[v].capitalize()}:")
        a("")
        _slices_table(L, r["test_slices"][v], k)

    # ---- gate
    a("## Gate (shipping decision)")
    a("")
    a(f"- Rule: {g['rule']}.")
    a(f"- LTR NDCG@{k} {_ci(g['ltr_ndcg'])}, B2 {_ci(g['b2_ndcg'])}.")
    a(f"- Difference {_ci(g['difference'], True)} -> **{'passed' if g['passed'] else 'failed'}**.")
    a(
        "- B2 is gated against because it is what ships otherwise; it is a weak baseline, so "
        "the gate is a floor, not evidence that the model is good. See LTR - B3 above."
    )
    a("")

    # ---- features
    imp = r["feature_importance_gain"]
    total = sum(imp.values()) or 1.0
    a("## Feature importance (gain)")
    a("")
    a("![Feature importance](figures/eval_feature_importance.png)")
    a("")
    a("| Rank | Feature | Gain share |")
    a("|---:|---|---:|")
    for i, (name, val) in enumerate(sorted(imp.items(), key=lambda kv: -kv[1])[:TOP_FEATURES]):
        a(f"| {i + 1} | `{name}` | {100 * val / total:.1f}% |")
    a("")

    # ---- caveats
    a("## Caveats")
    a("")
    a(
        "- The label is a proxy for productive practice (a chosen first solve within 14 days), "
        "not causal rating gain; the logged data has exposure/popularity bias (users solve what "
        "they happen to see, such as the latest rounds), which is why B1 and B3 are reported."
    )
    a(
        "- Popularity (B1, B3 and the popularity feature) is estimated from the 3,000 sampled "
        "users only, not all Codeforces users, so it is noisy for rarely attempted problems."
    )
    a(
        "- Candidate generation (the `trending` prefilter, the same score as B3) decides which "
        "problems any method can rank; most queries have no positive candidate, so the "
        "all-queries numbers are small for every method."
    )
    a(
        "- The sample is 3,000 users (oversampled in 1200-2100); CIs resample users, and slices "
        "with few users have wide intervals."
    )
    a(
        "- Problem ratings are Codeforces' current ratings; a problem's rating was not known "
        "during its own contest."
    )
    a(
        "- Validation also selected the early-stopping iteration, so validation metrics are "
        "optimistic; only the test numbers are unbiased."
    )
    a("")
    return "\n".join(L)
