"""Labels never fall before T (PLAN.md §8 leakage test, label half).

* Skill evaluation: for every (user, anchor T), each target attempt was first submitted after
  T, a positive label comes from a solve in (T, T + window], and problems solved at or before
  T are never targets.
* Ranking queries (task 24): every graded positive is a first solve in (T, T + 14 d]; no
  problem solved at or before T is ever a positive; and the query's labels (and features)
  are identical when everything dated after T + 14 d is appended, including re-solves, wrong
  submissions on the positives, virtual participation in their contests, rating changes,
  other users' solves and new problems.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cpcoach_core.attempts import SubmissionRecord
from cpcoach_core.popularity import SolveTimes
from cpcoach_core.problems import ProblemCatalog, ProblemRecord
from cpcoach_core.rating_history import RatingChangeRecord
from cpcoach_core.skill import SkillParams
from cpcoach_ml.dataset.load import iter_users, load_catalog
from cpcoach_ml.dataset.synthetic import DAY, C, synthetic, write_snapshot
from cpcoach_ml.evaluate.skill import predict_user, prepare_users
from cpcoach_ml.splits import make_splits
from cpcoach_ml.train.queries import LabelIndex, build_query, window_labels


def test_skill_targets_and_labels_are_strictly_after_t(tmp_path: Path) -> None:
    snap = write_snapshot(tmp_path / "v1", synthetic(n_users=8, seed=3))
    catalog = load_catalog(snap)
    users = prepare_users(iter_users(snap), catalog)
    window = 14 * DAY
    anchors = make_splits(C).test.anchors(14) + make_splits(C).validation.anchors(14)
    n_checked = 0
    for i, u in enumerate(users):
        preds = predict_user(u, i, catalog.tags, anchors, window, SkillParams())
        if preds is None:
            continue
        for k in range(len(preds)):
            t = int(preds.anchor[k])
            # The target row's attempt: first submitted in (T, T + window].
            rows = np.flatnonzero((u.row == preds.row[k]) & (u.t > t) & (u.t <= t + window))
            assert len(rows), "target attempt not inside (T, T + window]"
            if preds.y[k]:
                assert any(t < u.solved_at[r] <= t + window for r in rows)
            # Never a problem already solved by T.
            assert not np.any((u.row == preds.row[k]) & (u.solved_at <= t))
            n_checked += 1
    assert n_checked > 100


PARAMS = SkillParams(tau=300.0, h_days=90.0, b_ctx=(0.75, 2.98, 0.44, 2.9), tau_global=500.0)
WINDOW = 14 * DAY


def test_ranking_labels_only_use_t_to_t_plus_window(tmp_path: Path) -> None:
    snap = write_snapshot(tmp_path / "v1", synthetic(n_users=6, seed=11))
    catalog = load_catalog(snap)
    users = list(iter_users(snap))
    pop = SolveTimes.build(
        len(catalog),
        [
            (int(r), int(t))
            for u in users
            for idx in [LabelIndex.build(u.submissions, catalog)]
            for r, t in zip(idx.rows, idx.first_solve_at, strict=True)
        ],
    )
    anchors = [C - k * 20 * DAY for k in range(2, 14)]
    n_pos = 0
    for u in users:
        full = LabelIndex.build(u.submissions, catalog)
        for t in anchors:
            truncated = LabelIndex.build(u.submissions, catalog, as_of=t + WINDOW)
            a = window_labels(full, catalog, t=t, window_s=WINDOW, rating=1500.0)
            b = window_labels(truncated, catalog, t=t, window_s=WINDOW, rating=1500.0)
            for f in ("rows", "grade", "solved_at", "n_wrong"):
                assert np.array_equal(getattr(a, f), getattr(b, f))
            # Every positive is a first solve strictly after T and within the window.
            assert np.all((a.solved_at > t) & (a.solved_at <= t + WINDOW))
            for r in a.rows:
                key = catalog.keys[r]
                assert not any(
                    s.problem == key and s.verdict == "OK" and s.created_at <= t
                    for s in u.submissions
                )
            n_pos += len(a.rows)
    assert n_pos > 50

    # Append "future" data (after T + 14 d) to one user and rebuild a whole query.
    u = users[0]
    t = anchors[5]
    cutoff = t + WINDOW
    past = [s for s in u.submissions if s.created_at <= cutoff]
    base = build_query(past, u.rating_changes, catalog, pop, t=t, window_s=WINDOW, params=PARAMS)
    labelled = [catalog.keys[r] for r in base.row[base.y > 0]]
    assert labelled, "need positives among the candidates"
    future: list[SubmissionRecord[str]] = []
    sid = 10**9
    for i, key in enumerate(catalog.keys[:400]):  # solve / fail / virtual everything later
        cid = int(key[:-1])
        for ptype, verdict in (("VIRTUAL", "WRONG_ANSWER"), ("PRACTICE", "OK")):
            sid += 1
            future.append(SubmissionRecord(sid, key, cid, cutoff + 1 + i, ptype, verdict))
    for key in labelled:  # wrong tries on the positives after the window
        sid += 1
        future.append(
            SubmissionRecord(sid, key, int(key[:-1]), cutoff + 5, "PRACTICE", "WRONG_ANSWER")
        )
    changes = [*u.rating_changes, RatingChangeRecord(999, cutoff + 1, 1500, 3000)]
    later_pop = SolveTimes(
        n_rows=pop.n_rows,
        rows=np.concatenate([pop.rows, np.arange(len(catalog))]),
        times=np.concatenate([pop.times, np.full(len(catalog), cutoff + 1)]),
    )
    with_future = build_query(
        list(reversed(past + future)), changes, catalog, later_pop, t=t, window_s=WINDOW,
        params=PARAMS,
    )  # fmt: skip
    assert np.array_equal(base.row, with_future.row)
    assert np.array_equal(base.y, with_future.y)
    assert np.array_equal(base.x, with_future.x, equal_nan=True)
    assert base.n_pos == with_future.n_pos and np.array_equal(
        base.pos_grades, with_future.pos_grades
    )
    # A prebuilt full-history index gives the same query as the truncated one.
    via_full = build_query(
        u.submissions, u.rating_changes, catalog, pop, t=t, window_s=WINDOW, params=PARAMS,
        index=LabelIndex.build(u.submissions, catalog),
    )  # fmt: skip
    assert np.array_equal(base.y, via_full.y) and np.array_equal(base.x, via_full.x, equal_nan=True)


def test_ranking_catalog_growth_after_window_changes_nothing() -> None:
    t = 1_780_000_000
    recs = [ProblemRecord(f"{c}A", c, "A", 1200 + 10 * c, ["dp"], f"Round {c} (Div. 2)",
                          t - (60 - c) * DAY) for c in range(1, 50)]  # fmt: skip
    subs = [SubmissionRecord(i, f"{1 + i % 40}A", 1 + i % 40, t - 200 * DAY + i * DAY,
                             "PRACTICE", "WRONG_ANSWER") for i in range(40)]  # fmt: skip
    subs.append(SubmissionRecord(500, "45A", 45, t + DAY, "PRACTICE", "OK"))
    cat = ProblemCatalog.build(recs)
    bigger = ProblemCatalog.build(
        [*recs, ProblemRecord("900A", 900, "A", 1300, ["dp"], "Round 900", t + 30 * DAY)]
    )
    a = window_labels(LabelIndex.build(subs, cat), cat, t=t, window_s=WINDOW, rating=1600.0)
    b = window_labels(LabelIndex.build(subs, bigger), bigger, t=t, window_s=WINDOW, rating=1600.0)
    assert [cat.keys[r] for r in a.rows] == [bigger.keys[r] for r in b.rows] == ["45A"]
    assert a.grade.tolist() == b.grade.tolist() == [2]
