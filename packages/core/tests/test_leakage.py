"""Point-in-time leakage test (PLAN.md §8): state, candidates and features at T are identical
after appending anything dated after T.

Appended "future" data covers every input: submissions after T (new problems, re-solves of
problems failed before T, virtual/contest participation in contests the user practised before
T), rating changes after T, other users' solves after T (popularity) and catalog problems from
contests held after T.
"""

from __future__ import annotations

import numpy as np
import pytest

from cpcoach_core.attempts import SubmissionRecord
from cpcoach_core.candidates import generate_candidates
from cpcoach_core.features import build_features
from cpcoach_core.popularity import SolveTimes
from cpcoach_core.problems import TAGS, ProblemCatalog, ProblemRecord
from cpcoach_core.rating_history import RatingChangeRecord
from cpcoach_core.skill import SkillParams
from cpcoach_core.user_state import build_user_state

DAY = 86_400
T0 = 1_760_000_000
PARAMS = SkillParams(tau=300.0, h_days=90.0, b_ctx=(0.75, 2.98, 0.44, 2.9), tau_global=500.0)
PTYPES = ("PRACTICE", "PRACTICE", "PRACTICE", "CONTESTANT", "VIRTUAL", "OUT_OF_COMPETITION")
VERDICTS = ("OK", "OK", "WRONG_ANSWER", "TIME_LIMIT_EXCEEDED", "COMPILATION_ERROR", None)


def records(rng: np.random.Generator, contests: range) -> list[ProblemRecord[str]]:
    out = []
    for c in contests:
        for k, idx in enumerate("ABCDE"):
            out.append(
                ProblemRecord(
                    f"{c}{idx}",
                    c,
                    idx,
                    None if (c + k) % 9 == 0 else 800 + 350 * k + 100 * (c % 3),
                    list(rng.choice(TAGS, size=int(rng.integers(0, 3)), replace=False)),
                    f"Codeforces Round {c} (Div. {1 + c % 3})",
                    T0 + (c - 100) * 5 * DAY,
                )
            )
    return out


def history(
    rng: np.random.Generator, catalog: list[ProblemRecord[str]], start: int, end: int, n: int
) -> list[SubmissionRecord[str]]:
    subs = []
    for i, t in enumerate(np.sort(rng.integers(start, end, n))):
        p = catalog[int(rng.integers(0, len(catalog)))]
        subs.append(
            SubmissionRecord(
                id=10_000 + start // 1000 + i,
                problem=p.key,
                contest_id=p.contest_id,
                created_at=int(t),
                participant_type=PTYPES[int(rng.integers(0, len(PTYPES)))],
                verdict=VERDICTS[int(rng.integers(0, len(VERDICTS)))],
            )
        )
    return subs


@pytest.mark.parametrize("seed", range(6))
def test_nothing_after_t_changes_anything_at_t(seed: int) -> None:
    rng = np.random.default_rng(seed)
    t = T0 + int(rng.integers(100, 300)) * DAY
    past_catalog = records(rng, range(100, 100 + (t - T0) // (5 * DAY) + 100))
    past_catalog = [p for p in past_catalog if p.contest_start is not None and p.contest_start <= t]
    future_catalog = records(rng, range(1000, 1010))  # contests after T
    for p in future_catalog:
        assert p.contest_start is not None
    future_catalog = [
        ProblemRecord(p.key, p.contest_id, p.index, p.rating, p.tags, p.contest_name,
                      t + DAY + int(p.contest_id or 0))
        for p in future_catalog
    ]  # fmt: skip

    subs = history(rng, past_catalog, t - 400 * DAY, t + 1, 400)  # up to and including T
    changes = [
        RatingChangeRecord(100 + i, int(x), 0 if i == 0 else 1000, 1000 + 20 * i)
        for i, x in enumerate(np.sort(rng.integers(t - 300 * DAY, t, 12)))
    ]
    solves = [(int(rng.integers(0, len(past_catalog))), int(rng.integers(t - 500 * DAY, t)))
              for _ in range(3000)]  # fmt: skip

    # Future rows: new submissions on old and new problems (incl. solving everything failed
    # before T), participation in old contests, rating changes, popularity, new problems.
    future_subs = history(rng, past_catalog + future_catalog, t + 1, t + 200 * DAY, 300)
    future_subs += [
        SubmissionRecord(90_000_000 + i, s.problem, s.contest_id, t + 1 + i, "PRACTICE", "OK")
        for i, s in enumerate(subs)
    ]
    future_subs += [
        SubmissionRecord(95_000_000 + i, s.problem, s.contest_id, t + 2 * DAY, "VIRTUAL", "OK")
        for i, s in enumerate(subs[:50])
    ]
    future_changes = [RatingChangeRecord(999, t + DAY, 1220, 2400)]
    future_solves = [(int(rng.integers(0, len(past_catalog))), t + int(rng.integers(1, 10**7)))
                     for _ in range(3000)]  # fmt: skip

    def run(
        catalog_recs: list[ProblemRecord[str]],
        s: list[SubmissionRecord[str]],
        c: list[RatingChangeRecord],
        pop_solves: list[tuple[str, int]],
    ) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
        catalog = ProblemCatalog.build(catalog_recs)
        pop = SolveTimes.build(len(catalog), [(catalog.row[k], x) for k, x in pop_solves])
        state = build_user_state(s, c, catalog, as_of=t, params=PARAMS)
        counts = pop.counts_at(t)
        cands = generate_candidates(state, catalog, counts)
        x = build_features(state, catalog, cands.rows, counts)
        keys = [catalog.keys[r] for r in cands.rows]
        return keys, x, state.skill.theta, cands.is_upsolve

    keyed = [(past_catalog[r].key, x) for r, x in solves]
    future_keyed = [(past_catalog[r].key, x) for r, x in future_solves]
    before = run(past_catalog, subs, changes, keyed)
    after = run(
        past_catalog + future_catalog,
        list(reversed(subs + future_subs)),  # order of the input does not matter either
        future_changes + changes,
        keyed + future_keyed,
    )
    assert before[0] == after[0]  # same candidates
    assert len(before[0]) > 20
    assert np.array_equal(before[1], after[1], equal_nan=True)  # same features
    assert np.array_equal(before[2], after[2])  # same skills
    assert np.array_equal(before[3], after[3])
    # Sanity: the future data really is different (otherwise the test proves nothing).
    catalog = ProblemCatalog.build(past_catalog + future_catalog)
    later = build_user_state(subs + future_subs, changes + future_changes, catalog,
                             as_of=t + 300 * DAY, params=PARAMS)  # fmt: skip
    assert later.rating == 2400 and later.solved.sum() > 0
