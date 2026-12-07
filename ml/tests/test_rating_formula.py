"""Rating-formula validation pipeline (task 29) on a synthetic snapshot whose published changes
were produced by the formula itself (with the two-pool and new-account rules): every group must
come out exact, and the single-pool variant must not."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from cpcoach_core.rating import compute_deltas, displayed_delta, first_timers_out_of_pool
from cpcoach_core.rating_history import NEW_ACCOUNT_OFFSET
from cpcoach_ml.dataset.snapshot import SCHEMAS
from cpcoach_ml.evaluate.rating_formula import run_rating_eval

DAY = 86_400
T0 = 1_780_000_000


def synthetic_snapshot(path: Path, n_users: int = 400, n_contests: int = 12) -> Path:
    rng = np.random.default_rng(1)
    true = rng.normal(1500, 300, n_users)
    shown = np.zeros(n_users, dtype=np.int64)  # displayed rating (new-system accounts start at 0)
    played = np.zeros(n_users, dtype=np.int64)
    old_system = rng.random(n_users) < 0.5
    shown[old_system] = rng.integers(1000, 2200, int(old_system.sum()))
    played[old_system] = 10
    rows = []
    for c in range(n_contests):
        joined = np.flatnonzero(rng.random(n_users) < 0.6 if c else old_system)
        perf = true[joined] + rng.normal(0, 200, len(joined))
        rank = 1 + np.argsort(np.argsort(-perf))
        new = ~old_system[joined]
        prior = played[joined]
        off = np.array(NEW_ACCOUNT_OFFSET)
        eff = np.where(new, shown[joined] + off[np.minimum(prior, 6)], shown[joined])
        d = compute_deltas(eff, rank, in_pool=first_timers_out_of_pool(prior))
        disp = np.where(new, displayed_delta(d, prior), d)
        for i, u in enumerate(joined):
            rows.append({"contest_id": 100 + c, "handle": f"u{u}", "rank": int(rank[i]),
                         "old_rating": int(shown[u]), "new_rating": int(shown[u] + disp[i]),
                         "rated_at": T0 + c * DAY})  # fmt: skip
        shown[joined] += disp
        played[joined] += 1
    path.mkdir()
    pl.DataFrame(rows, schema=SCHEMAS["rating_changes"]).write_parquet(
        path / "rating_changes.parquet"
    )
    pl.DataFrame(
        [{"id": 100 + c, "name": f"Round {c}", "type": "CF", "phase": "FINISHED",
          "frozen": False, "duration_s": 7200, "start_time": T0 + c * DAY - 7200,
          "rating_changes_rows": None} for c in range(n_contests)],
        schema=SCHEMAS["contests"],
    ).write_parquet(path / "contests.parquet")  # fmt: skip
    (path / "manifest.json").write_text(
        json.dumps({"version": "synthetic", "crawl_date": "x", "crawl_date_ts": T0 + 99 * DAY})
    )
    return path


def test_validation_report_on_formula_generated_changes(tmp_path: Path) -> None:
    snap = synthetic_snapshot(tmp_path / "snap")
    r = run_rating_eval(snap, tmp_path / "reports", n_contests=8)
    assert r["n_contests"] == 8
    two_pool = r["overall"]["first_timers_out"]
    for g in ("established", "new_1_5", "first"):
        assert two_pool[g]["n"] > 0
        assert two_pool[g]["exact"] == 1.0 and two_pool[g]["mae"] == 0.0
    assert r["overall"]["published"]["established"]["exact"] < 1.0
    md = (tmp_path / "reports" / "rating_formula.md").read_text()
    assert "100.0% exact" in md and "## Per contest" in md
    assert json.loads((tmp_path / "reports" / "rating_formula.json").read_text())["n_contests"] == 8
