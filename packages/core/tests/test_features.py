"""core.features: spec, hand-checked values, NaN semantics, determinism (PLAN.md §5.4)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from cpcoach_core.attempts import AttemptContext, SubmissionRecord
from cpcoach_core.candidates import generate_candidates
from cpcoach_core.features import (
    FEATURE_INDEX,
    FEATURE_NAMES,
    FEATURE_SPEC,
    SKILL_FEATURES,
    build_features,
    feature_spec,
    user_features,
)
from cpcoach_core.problems import DIVISIONS, N_TAGS, TAG_INDEX, ProblemCatalog, ProblemRecord
from cpcoach_core.rating_history import RatingChangeRecord
from cpcoach_core.skill import CONTEXT_CODE, SkillParams
from cpcoach_core.user_state import build_user_state

DAY = 86_400
T = 1_780_000_000
PARAMS = SkillParams()

CAT = ProblemCatalog.build(
    [
        ProblemRecord(
            "1A", 1, "A", 1200, ["dp", "math"], "Codeforces Round 1 (Div. 2)", T - 90 * DAY
        ),
        ProblemRecord("1B", 1, "B", 1600, ["dp"], "Codeforces Round 1 (Div. 2)", T - 90 * DAY),
        ProblemRecord("2A", 2, "A", 1800, ["greedy"], "Codeforces Round 2 (Div. 1)", T - 30 * DAY),
        ProblemRecord("2B", 2, "B", 1900, [], "Codeforces Round 2 (Div. 1)", T - 30 * DAY),
        ProblemRecord("3A", 3, "A", 1700, ["math"], "Kotlin Heroes", T - 10 * DAY),
    ]
)
R = CAT.row


def sub(
    sid: int, key: str, t: int, verdict: str = "OK", ptype: str = "PRACTICE"
) -> SubmissionRecord[str]:
    return SubmissionRecord(sid, key, int(key[:-1]), t, ptype, verdict)


SUBS = [
    sub(1, "1A", T - 89 * DAY, "OK", "CONTESTANT"),
    sub(2, "1B", T - 89 * DAY + 600, "WRONG_ANSWER", "CONTESTANT"),
    sub(3, "2A", T - 20 * DAY, "WRONG_ANSWER"),
    sub(4, "2A", T - 20 * DAY + 60, "OK"),
    sub(5, "3A", T - 5 * DAY, "WRONG_ANSWER"),
    sub(6, "3A", T - 4 * DAY, "TIME_LIMIT_EXCEEDED"),
    sub(7, "1A", T - 40 * DAY, "OK"),  # resubmission (upsolve context)
]
CHANGES = [  # effective ratings 1500, 1550, 1600, 1580, 1700, 1750 (old account)
    RatingChangeRecord(10 + i, T - (200 - 30 * i) * DAY, old, new)
    for i, (old, new) in enumerate(
        [(1450, 1500), (1500, 1550), (1550, 1600), (1600, 1580), (1580, 1700), (1700, 1750)]
    )
]


def state():  # type: ignore[no-untyped-def]
    return build_user_state(SUBS, CHANGES, CAT, as_of=T, params=PARAMS)


def test_spec_is_ordered_unique_and_float32() -> None:
    names = [f.name for f in FEATURE_SPEC]
    assert len(names) == len(set(names)) == len(FEATURE_NAMES)
    assert names[0] == "user_rating" and names[-1] == "prior_failed_attempt"
    assert sum(n.startswith("tag_") for n in names) == N_TAGS
    assert sum(n.startswith("div_") for n in names) == len(DIVISIONS) + 1
    assert all(f.dtype == "float32" for f in FEATURE_SPEC)
    assert set(SKILL_FEATURES) <= set(names)
    doc = feature_spec()
    assert json.loads(json.dumps(doc)) == doc and doc["features"][0] == {
        "name": "user_rating",
        "dtype": "float32",
    }
    assert "tag_two_pointers" in names and "tag_2_sat" in names and "div_div1_2" in names


def test_user_features_by_hand() -> None:
    s = state()
    u = dict(zip(FEATURE_NAMES, user_features(s), strict=False))
    assert u["user_rating"] == 1750 and u["user_rated"] == 1
    # 3-year window covers all six changes.
    assert u["user_max_rating_3y"] == 1750 and u["user_contests_3y"] == 6
    # Last five: 1550 1600 1580 1700 1750 -> least-squares slope 500 / 10 = 50 per contest.
    assert u["user_rating_slope_5"] == pytest.approx(50.0)
    assert u["user_days_since_contest"] == pytest.approx(50.0)
    # Last 30 days: submissions 3, 4, 5, 6; attempts 2A (solved), 3A (not): 1/2.
    assert u["user_subs_30d"] == 4 and u["user_solve_rate_30d"] == 0.5
    assert u["user_theta_global"] == pytest.approx(s.skill.theta_global)


def test_user_features_without_history_are_nan() -> None:
    s = build_user_state([], [], CAT, as_of=T, params=PARAMS)
    u = dict(zip(FEATURE_NAMES, user_features(s), strict=False))
    assert u["user_rated"] == 0 and u["user_rating"] == PARAMS.unrated_mean
    for name in (
        "user_max_rating_3y",
        "user_rating_slope_5",
        "user_days_since_contest",
        "user_solve_rate_30d",
    ):
        assert math.isnan(u[name]), name
    assert u["user_contests_3y"] == 0 and u["user_subs_30d"] == 0


def test_problem_and_pair_features_by_hand() -> None:
    s = state()
    rows = np.array([R["1B"], R["2B"], R["3A"]])
    pop = np.array([7, 3, 0, 1, 0], dtype=np.int64)
    x = build_features(s, CAT, rows, pop)
    assert x.dtype == np.float32 and x.shape == (3, len(FEATURE_SPEC))

    def f(i: int, name: str) -> float:
        return float(x[i, FEATURE_INDEX[name]])

    # Problem features.
    assert f(0, "prob_rating") == 1600 and f(0, "tag_dp") == 1 and f(0, "tag_math") == 0
    assert f(0, "div_div2") == 1 and f(1, "div_div1") == 1 and f(2, "div_unknown") == 1
    assert sum(f(0, n) for n in FEATURE_NAMES if n.startswith("div_")) == 1
    assert f(1, "prob_index") == 1 and f(2, "prob_index") == 0
    assert f(0, "prob_age_days") == 90 and f(2, "prob_age_days") == 10
    assert f(0, "prob_log_popularity") == pytest.approx(math.log1p(3))  # row 1B -> pop[1]

    # User x problem.
    sk = s.skill
    dp = TAG_INDEX["dp"]
    assert f(0, "rating_gap") == 1600 - 1750
    assert f(0, "skill_gap_min") == pytest.approx(1600 - sk.theta[dp], abs=1e-3)
    assert f(0, "skill_gap_mean") == pytest.approx(1600 - sk.theta[dp], abs=1e-3)
    assert f(1, "skill_gap_min") == pytest.approx(1900 - sk.theta_global, abs=1e-3)  # untagged
    assert f(0, "weakness") == pytest.approx(
        (sk.theta_global - sk.theta[dp]) / sk.sigma[dp], abs=1e-4
    )
    assert f(1, "weakness") == 0
    # dp last attempted at T - 40 days (1A upsolve); math at T - 5 days (3A).
    assert f(0, "days_since_tag_practice") == pytest.approx(40.0)
    assert f(2, "days_since_tag_practice") == pytest.approx(5.0)
    assert math.isnan(f(1, "days_since_tag_practice"))  # untagged
    # 1B: from contest 1 (took part) and failed there; 3A failed in practice.
    assert f(0, "is_upsolve") == 1 and f(0, "prior_failed_attempt") == 1
    assert f(1, "is_upsolve") == 0 and f(1, "prior_failed_attempt") == 0
    assert f(2, "is_upsolve") == 0 and f(2, "prior_failed_attempt") == 1
    # p_solve uses the upsolve bias for upsolve candidates, practice otherwise.
    tags = CAT.tags[rows]
    up = sk.p_solve(CAT.rating[rows[:1]], tags[:1], CONTEXT_CODE[AttemptContext.UPSOLVE])
    pr = sk.p_solve(CAT.rating[rows[2:]], tags[2:], CONTEXT_CODE[AttemptContext.PRACTICE])
    assert f(0, "p_solve") == pytest.approx(float(up[0]), rel=1e-6)
    assert f(2, "p_solve") == pytest.approx(float(pr[0]), rel=1e-6)
    # User columns are the same on every row.
    assert np.array_equal(x[0, :9], x[2, :9])


def test_features_are_deterministic_and_follow_candidates() -> None:
    s = state()
    pop = np.ones(len(CAT), dtype=np.int64)
    cands = generate_candidates(s, CAT, pop)
    a = build_features(s, CAT, cands.rows, pop)
    b = build_features(state(), CAT, cands.rows, pop)
    assert np.array_equal(a, b, equal_nan=True)
    assert np.array_equal(a[:, FEATURE_INDEX["is_upsolve"]], cands.is_upsolve)
    assert build_features(s, CAT, np.zeros(0, dtype=np.int64), pop).shape == (0, len(FEATURE_SPEC))
