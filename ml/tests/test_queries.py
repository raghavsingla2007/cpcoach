"""Ranking queries and graded labels (PLAN.md §5.3, task 24)."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from cpcoach_core.attempts import SubmissionRecord
from cpcoach_core.problems import ProblemCatalog, ProblemRecord
from cpcoach_core.skill import SkillParams
from cpcoach_ml.dataset.load import iter_users, load_catalog
from cpcoach_ml.dataset.synthetic import DAY, C, synthetic, write_snapshot
from cpcoach_ml.splits import Window, make_splits
from cpcoach_ml.train.config import RankingConfig
from cpcoach_ml.train.queries import (
    LabelIndex,
    RankingSplit,
    build_ranking_dataset,
    grade,
    load_meta,
    load_split,
    month_anchors,
    window_labels,
)

T = 1_780_000_000
W = 14 * DAY


def test_grade_table_boundaries() -> None:
    r = 1500.0
    d = np.array([1299, 1300, 1500, 1600, 1601, 2500, 800], dtype=np.float64)
    wrong = np.array([0, 0, 0, 0, 0, 0, 1])
    assert grade(d, r, wrong).tolist() == [1, 2, 2, 2, 3, 3, 3]


def _catalog() -> ProblemCatalog[str]:
    recs = [
        ProblemRecord("1A", 1, "A", 1000, ["math"], "Round 1 (Div. 2)", T - 100 * DAY),
        ProblemRecord("1B", 1, "B", 1500, ["dp"], "Round 1 (Div. 2)", T - 100 * DAY),
        ProblemRecord("1C", 1, "C", 2000, ["dp"], "Round 1 (Div. 2)", T - 100 * DAY),
        ProblemRecord("1D", 1, "D", None, ["dp"], "Round 1 (Div. 2)", T - 100 * DAY),
        ProblemRecord("2A", 2, "A", 1400, ["greedy"], "Round 2 (Div. 2)", T + 2 * DAY),
        ProblemRecord("3A", 3, "A", 1450, ["greedy"], "Round 3 (Div. 2)", T - 50 * DAY),
    ]
    return ProblemCatalog.build(recs)


def sub(
    sid: int, key: str, t: int, verdict: str | None = "OK", ptype: str = "PRACTICE"
) -> SubmissionRecord[str]:
    cid = int(key[:-1])
    return SubmissionRecord(sid, key, cid, t, ptype, verdict)


def test_window_labels_rules() -> None:
    cat = _catalog()
    subs = [
        sub(1, "1A", T - 10 * DAY),  # solved before T: never a positive
        sub(2, "1A", T + DAY),  # ... even when re-solved in the window
        sub(3, "1B", T - 20 * DAY, "WRONG_ANSWER"),  # wrong before T counts for grade 3
        sub(4, "1B", T + 2 * DAY),
        sub(5, "1C", T + 3 * DAY),  # hard: grade 3
        sub(6, "1D", T + 3 * DAY),  # unrated: not labelled
        sub(7, "2A", T + 4 * DAY, ptype="CONTESTANT"),  # contest solve: assigned, not chosen
        sub(8, "3A", T + 15 * DAY),  # after the window
        sub(9, "3A", T + 5 * DAY, "COMPILATION_ERROR"),  # not a wrong try
    ]
    idx = LabelIndex.build(subs, cat)
    lab = window_labels(idx, cat, t=T, window_s=W, rating=1500.0)
    keys = [cat.keys[r] for r in lab.rows]
    assert keys == ["1B", "1C"]
    assert lab.grade.tolist() == [3, 3]
    assert lab.n_wrong.tolist() == [1, 0]
    assert lab.n_unrated == 1
    assert all(T < s <= T + W for s in lab.solved_at)
    # Without the earlier wrong try, 1B (= R_u) is grade 2; a low rating makes it grade 3.
    idx2 = LabelIndex.build([s for s in subs if s.id != 3], cat)
    assert window_labels(idx2, cat, t=T, window_s=W, rating=1500.0).grade.tolist() == [2, 3]
    assert window_labels(idx2, cat, t=T, window_s=W, rating=2000.0).grade.tolist() == [1, 2]
    rows = np.array([cat.row[k] for k in ("1A", "1B", "1C", "3A")])
    assert lab.grades_for(rows).tolist() == [0, 3, 3, 0]


def test_upsolve_and_virtual_solves_are_chosen() -> None:
    cat = _catalog()
    subs = [
        sub(1, "3A", T - 50 * DAY, "WRONG_ANSWER", ptype="CONTESTANT"),
        sub(2, "3A", T + DAY),  # PRACTICE after taking part: upsolve
        sub(3, "1C", T + DAY, ptype="VIRTUAL"),
    ]
    lab = window_labels(LabelIndex.build(subs, cat), cat, t=T, window_s=W, rating=1500.0)
    assert sorted(cat.keys[r] for r in lab.rows) == ["1C", "3A"]
    assert lab.grades_for(np.array([cat.row["3A"]])).tolist() == [3]  # failed in the contest


def test_month_anchors_one_per_month_inside_window() -> None:
    start = int(datetime(2025, 1, 20, tzinfo=UTC).timestamp())
    end = int(datetime(2025, 4, 10, tzinfo=UTC).timestamp())
    w = Window("x", start, end)
    a = month_anchors(w, "alice", 1)
    assert len(a) == 4  # Jan (from the 20th), Feb, Mar, Apr (to the 10th)
    assert all(start <= t <= end for t in a)
    months = [datetime.fromtimestamp(t, UTC).month for t in a]
    assert months == [1, 2, 3, 4]
    assert month_anchors(w, "alice", 1) == a  # reproducible
    assert month_anchors(w, "bob", 1) != a  # per handle
    assert month_anchors(w, "alice", 2) != a  # per seed


def _cfg(tmp: Path, **kw: object) -> RankingConfig:
    base = RankingConfig(
        label_window_days=14,
        min_prior_submissions=30,
        max_train_queries=10_000,
        seed=5,
        workers=1,
        skill_params=tmp / "unused.json",
        data_dir=tmp / "ranking",
        models_dir=tmp / "models",
        reports_dir=tmp / "reports",
        k=10,
        bootstrap_resamples=50,
    )
    return replace(base, **kw)  # type: ignore[arg-type]


PARAMS = SkillParams(tau=300.0, h_days=90.0, b_ctx=(0.75, 2.98, 0.44, 2.9), tau_global=500.0)


@pytest.fixture(scope="module")
def ranking(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, RankingConfig]:
    tmp = tmp_path_factory.mktemp("rank")
    snap = write_snapshot(tmp / "snap", synthetic(n_users=12, seed=4))
    cfg = _cfg(tmp, max_train_queries=40)
    out = build_ranking_dataset(snap, cfg, make_splits(C), params=PARAMS, chunk_size=5)
    return snap, out.out_dir, cfg


def test_dataset_invariants(ranking: tuple[Path, Path, RankingConfig]) -> None:
    snap, out, cfg = ranking
    meta = load_meta(out)
    catalog = load_catalog(snap)
    users = {u.handle: u for u in iter_users(snap)}
    handles = meta["handles"]
    splits = make_splits(C)
    windows = {w.name: w for w in splits}
    total = 0
    for name in ("train", "validation", "test"):
        s = load_split(out, name)
        summary = meta["splits_summary"][name]
        assert summary["queries"] == s.n_queries
        assert s.X.dtype == np.float32 and s.X.shape == (len(s.y), len(meta["feature_names"]))
        assert len(s.q_start) == s.n_queries + 1 and s.q_start[-1] == len(s.y)
        assert np.all(s.group_sizes <= 200)
        seen: set[tuple[int, int, int]] = set()
        for q in range(s.n_queries):
            t = int(s.q_anchor[q])
            w = windows[name]
            assert w.start <= t <= w.end
            d = datetime.fromtimestamp(t, UTC)
            key = (int(s.q_user[q]), d.year, d.month)
            assert key not in seen  # <= 1 anchor per user per month
            seen.add(key)
            u = users[handles[int(s.q_user[q])]]
            assert sum(x.created_at <= t for x in u.submissions) >= cfg.min_prior_submissions
            assert s.q_n_pos[q] >= 1
            ys = s.y[s.q_start[q] : s.q_start[q + 1]]
            rows = s.row[s.q_start[q] : s.q_start[q + 1]]
            # Every labelled candidate was first solved (chosen context) in (T, T + 14 d].
            for r, g in zip(rows, ys, strict=True):
                solves = [
                    x.created_at
                    for x in u.submissions
                    if x.problem == catalog.keys[r] and x.verdict == "OK"
                ]
                if g > 0:
                    assert solves and t < min(solves) <= t + 14 * DAY
                else:
                    assert not solves or not (t < min(solves) <= t + 14 * DAY)
        total += s.n_queries
    assert load_split(out, "train").n_queries <= 40
    assert meta["splits_summary"]["train"]["eligible"] > 40  # the cap was applied
    assert total > 60


def test_dataset_is_deterministic(
    ranking: tuple[Path, Path, RankingConfig], tmp_path: Path
) -> None:
    snap, out, cfg = ranking
    again = build_ranking_dataset(
        snap, replace(cfg, data_dir=tmp_path), make_splits(C), params=PARAMS, chunk_size=7
    )
    for name in ("train", "validation", "test"):
        a, b = load_split(out, name), load_split(again.out_dir, name)
        for f in ("X", "y", "row", "b1", "b2", "b3", "q_user", "q_anchor", "q_start"):
            assert np.array_equal(getattr(a, f), getattr(b, f), equal_nan=True), (name, f)


def test_split_subset_and_concat(ranking: tuple[Path, Path, RankingConfig]) -> None:
    _, out, _ = ranking
    s = load_split(out, "train")
    picked = np.array([2, 0, 5])
    sub_ = s.subset(picked)
    assert sub_.n_queries == 3
    assert np.array_equal(sub_.q_anchor, s.q_anchor[picked])
    for i, q in enumerate(picked):
        assert np.array_equal(
            sub_.y[sub_.q_start[i] : sub_.q_start[i + 1]], s.y[s.q_start[q] : s.q_start[q + 1]]
        )
    both = RankingSplit.concat("x", [s.subset(np.array([0])), s.subset(np.array([1]))])
    assert np.array_equal(both.y, s.subset(np.array([0, 1])).y)
    assert np.array_equal(both.q_n_pos_cand(), s.q_n_pos_cand()[:2])
