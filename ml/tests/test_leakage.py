"""Labels never fall before T (PLAN.md §8 leakage test, label half).

For every (user, anchor T) of the skill evaluation, each target attempt was first submitted
after T, a positive label comes from a solve in (T, T + window], and problems solved at or
before T are never targets. (Task 24 extends this to the ranking queries' graded labels.)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cpcoach_core.skill import SkillParams
from cpcoach_ml.dataset.load import iter_users, load_catalog
from cpcoach_ml.dataset.synthetic import DAY, C, synthetic, write_snapshot
from cpcoach_ml.evaluate.skill import predict_user, prepare_users
from cpcoach_ml.splits import make_splits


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
