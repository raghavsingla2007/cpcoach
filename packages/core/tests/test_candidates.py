"""core.user_state, core.popularity, core.candidates and core.baselines (PLAN.md §5.3, §5.5)."""

from __future__ import annotations

import numpy as np
import pytest

from cpcoach_core.attempts import SubmissionRecord
from cpcoach_core.baselines import (
    B2_SIGMA,
    b1_popularity,
    b2_heuristic,
    b3_recency,
    tag_deficits,
    weak_tag_weight,
)
from cpcoach_core.candidates import (
    MAX_CANDIDATES,
    eligible,
    generate_candidates,
)
from cpcoach_core.popularity import SolveTimes
from cpcoach_core.problems import TAG_INDEX, ProblemCatalog, ProblemRecord
from cpcoach_core.rating_history import RatingChangeRecord
from cpcoach_core.skill import SkillParams
from cpcoach_core.user_state import NEVER, UserState, build_user_state

DAY = 86_400
T = 1_780_000_000
PARAMS = SkillParams()


def catalog() -> ProblemCatalog[str]:
    """Contest c (1..30) starts at T - (31 - c) days; problems A..E rated 800..2400."""
    recs = []
    for c in range(1, 31):
        for k, idx in enumerate("ABCDE"):
            recs.append(
                ProblemRecord(
                    f"{c}{idx}",
                    c,
                    idx,
                    800 + 400 * k,
                    ["dp"] if k % 2 else ["greedy", "math"],
                    f"Codeforces Round {c} (Div. 2)",
                    T - (31 - c) * DAY,
                )
            )
    recs.append(ProblemRecord("99A", 99, "A", None, ["dp"], None, None))  # unrated
    return ProblemCatalog.build(recs)


CAT = catalog()


def sub(
    sid: int, key: str, t: int, verdict: str = "OK", ptype: str = "PRACTICE"
) -> SubmissionRecord[str]:
    return SubmissionRecord(sid, key, int(key[:-1]), t, ptype, verdict)


def state(subs: list[SubmissionRecord[str]], rating: int | None = 1600) -> UserState[str]:
    changes = [] if rating is None else [RatingChangeRecord(1, T - 100 * DAY, 1500, rating)]
    return build_user_state(subs, changes, CAT, as_of=T, params=PARAMS)


# --------------------------------------------------------------------------- user state
def test_user_state_is_point_in_time() -> None:
    subs = [
        sub(1, "1B", T - 50 * DAY),
        sub(2, "2C", T - 10 * DAY, "WRONG_ANSWER"),
        sub(3, "2C", T + DAY),  # after T: ignored
        sub(4, "3A", T - DAY, "WRONG_ANSWER", "CONTESTANT"),
        sub(5, "4A", T + DAY, "OK", "CONTESTANT"),  # contest after T: not an upsolve source
    ]
    changes = [
        RatingChangeRecord(1, T - 100 * DAY, 1500, 1600),
        RatingChangeRecord(2, T + DAY, 1600, 1900),  # after T
    ]
    s = build_user_state(subs, changes, CAT, as_of=T, params=PARAMS)
    row = CAT.row
    assert s.rated and s.rating == 1600 and s.history.count_at(10**10) == 1
    assert s.solved[row["1B"]] and not s.solved[row["2C"]]
    assert s.failed[row["2C"]] and s.failed[row["3A"]] and not s.failed[row["1B"]]
    assert s.last_submit_at[row["2C"]] == T - 10 * DAY
    assert s.last_submit_at[row["5A"]] == NEVER
    assert s.upsolve[row["3E"]] and not s.upsolve[row["4A"]] and not s.upsolve[row["1A"]]
    assert len(s.submissions_at) == 3 and s.submissions_at.max() <= T


def test_unrated_user_gets_the_skill_estimate() -> None:
    s = state([sub(i, f"{i}C", T - (40 - i) * DAY) for i in range(1, 20)], rating=None)
    assert not s.rated
    assert s.rating == s.skill.theta_global > 1200  # solved many 1600s


# --------------------------------------------------------------------------- popularity
def test_popularity_as_of() -> None:
    st = SolveTimes.build(4, [(0, 100), (0, 200), (2, 150), (0, 300)])
    assert st.counts_at(99).tolist() == [0, 0, 0, 0]
    assert st.counts_at(200).tolist() == [2, 0, 1, 0]  # inclusive
    assert st.counts_at(10**9).tolist() == [3, 0, 1, 0]
    frozen = SolveTimes.frozen(st.counts_at(250), at=250)
    assert frozen.counts_at(10**9).tolist() == [2, 0, 1, 0]
    with pytest.raises(ValueError):
        frozen.counts_at(100)
    with pytest.raises(ValueError):
        SolveTimes.build(2, [(5, 1)])
    assert SolveTimes.build(3, []).counts_at(1).tolist() == [0, 0, 0]


# --------------------------------------------------------------------------- candidates
def test_candidates_respect_window_solved_recent_and_cap() -> None:
    subs = [
        sub(1, "5C", T - 30 * DAY),  # solved: excluded
        sub(2, "6C", T - 2 * DAY, "WRONG_ANSWER"),  # submitted in the last 3 days: excluded
        sub(3, "7C", T - 4 * DAY, "WRONG_ANSWER"),  # 4 days ago: still a candidate
    ]
    s = state(subs)
    pop = np.arange(len(CAT), dtype=np.int64)
    c = generate_candidates(s, CAT, pop)
    keys = {CAT.keys[r] for r in c.rows}
    assert "5C" not in keys and "6C" not in keys and "7C" in keys
    assert "99A" not in keys  # unrated
    ratings = CAT.rating[c.rows]
    assert ratings.min() >= 1600 - 300 and ratings.max() <= 1600 + 500
    assert list(c.rows) == sorted(c.rows) and len(set(c.rows)) == len(c.rows)
    assert not c.is_upsolve.any()
    assert c.n_eligible_window == len(c)  # small catalog: nothing capped
    small = generate_candidates(s, CAT, pop, prefilter="popularity", max_candidates=5)
    assert len(small) == 5
    # Popularity prefilter keeps the most popular rows (here: the highest row numbers).
    expected = np.sort(np.array(sorted(c.rows, key=lambda r: -pop[r])[:5]))
    assert np.array_equal(small.rows, expected)
    assert len(generate_candidates(s, CAT, pop, prefilter="heuristic", max_candidates=5)) == 5
    with pytest.raises(ValueError):
        generate_candidates(s, CAT, pop, prefilter="nope", max_candidates=5)  # type: ignore[arg-type]
    assert eligible(s, CAT).sum() == len(CAT) - 3  # 5C, 6C, 99A


def test_trending_prefilter_favours_recent_and_popular() -> None:
    s = state([])
    pop = np.zeros(len(CAT), dtype=np.int64)
    pop[CAT.row["1C"]] = 100  # 30 days old, 100 solves: (1 + 100) / 30 ~ 3.4
    c = generate_candidates(s, CAT, pop, max_candidates=2)
    # 30C (1 day old, 0 solves: 1.0) and 1C (3.4) beat everything else in the window.
    assert [CAT.keys[r] for r in c.rows] == ["1C", "30C"]


def test_problems_from_contests_after_t_are_not_candidates() -> None:
    later = ProblemCatalog.build(
        [
            ProblemRecord("1A", 1, "A", 1600, [], "Round", T - DAY),
            ProblemRecord("2A", 2, "A", 1600, [], "Round", T + DAY),  # did not exist at T
            ProblemRecord("3A", 3, "A", 1600, [], None, None),  # unknown contest
        ]
    )
    s = build_user_state(
        [], [RatingChangeRecord(1, T - DAY, 1500, 1600)], later, as_of=T, params=PARAMS
    )
    c = generate_candidates(s, later, np.zeros(3, dtype=np.int64))
    assert [later.keys[r] for r in c.rows] == ["1A"]


def test_upsolves_are_always_included_most_recent_first() -> None:
    # Took part in contests 2 and 20; solved 20A in the contest.
    subs = [
        sub(1, "2A", T - 29 * DAY, "WRONG_ANSWER", "CONTESTANT"),
        sub(2, "20A", T - 11 * DAY, "OK", "CONTESTANT"),
    ]
    s = state(subs, rating=1200)
    pop = np.zeros(len(CAT), dtype=np.int64)
    c = generate_candidates(s, CAT, pop, max_candidates=4, max_upsolve=3)
    keys = [CAT.keys[r] for r in c.rows]
    # Upsolves <= R + 500 (1700): 20B 20C (20A solved), 2A 2B 2C; D, E too hard. Most recent
    # contest first, then problem letter, capped at 3; then one window slot.
    ups = [CAT.keys[r] for r in c.rows[c.is_upsolve]]
    assert sorted(ups) == ["20B", "20C", "2A"]
    assert len(keys) == 4
    one = generate_candidates(s, CAT, pop, prefilter="popularity", max_candidates=2, max_upsolve=1)
    # The single upsolve slot goes to the most recent contest (20B); the window slot goes to
    # the lowest row among popularity ties (1B), which is not an upsolve. A window pick from
    # a contest the user took part in would still be flagged is_upsolve (a feature).
    assert one.rows.tolist() == [CAT.row["1B"], CAT.row["20B"]]
    assert one.is_upsolve.tolist() == [False, True]
    # Upsolves even outside the rating window (800 < 1200 - 300) are included.
    assert CAT.row["2A"] in c.rows


def test_candidates_never_exceed_the_cap() -> None:
    s = state([])
    c = generate_candidates(s, CAT, np.zeros(len(CAT), np.int64), max_candidates=3)
    assert len(c) == 3 and MAX_CANDIDATES == 200


def test_candidates_are_deterministic() -> None:
    s = state([sub(1, "5C", T - 30 * DAY)])
    pop = np.ones(len(CAT), dtype=np.int64)  # all ties: broken by row
    a = generate_candidates(s, CAT, pop, prefilter="popularity", max_candidates=7)
    b = generate_candidates(s, CAT, pop, prefilter="popularity", max_candidates=7)
    assert np.array_equal(a.rows, b.rows)


# --------------------------------------------------------------------------- baselines
def test_b1_is_as_of_popularity() -> None:
    counts = np.array([5, 0, 9], dtype=np.int64)
    assert b1_popularity(counts, np.array([2, 0])).tolist() == [9.0, 5.0]


def test_b3_is_solves_over_contest_age() -> None:
    cat = ProblemCatalog.build(
        [
            ProblemRecord("1A", 1, "A", 1200, [], "Round 1", T - 10 * DAY),
            ProblemRecord("2A", 2, "A", 1200, [], "Round 2", T - 100 * DAY),
            ProblemRecord("3A", 3, "A", 1200, [], "Round 3", T - 3600),  # < 1 day: age 1
        ]
    )
    counts = np.array([4, 99, 0], dtype=np.int64)
    got = b3_recency(cat, counts, np.array([0, 1, 2]), T)
    assert got.tolist() == pytest.approx([5 / 10, 100 / 100, 1.0])


def test_b2_prefers_rating_near_target_and_weak_tags() -> None:
    s = state([])
    rows = np.array([CAT.row["1C"], CAT.row["1B"], CAT.row["1D"]])  # 1600, 1200, 2000
    scores = b2_heuristic(s, CAT, rows)
    # Target 1700: 1600 is closest.
    assert scores[0] == scores.max()
    assert scores[0] == pytest.approx(np.exp(-0.5 * (100 / B2_SIGMA) ** 2))  # no weak tags

    # A user weak in dp: dp problems get a weight > 1.
    weak = [sub(i, f"{i}B", T - (40 - i) * DAY, "WRONG_ANSWER") for i in range(1, 25)]
    strong = [sub(100 + i, f"{i}A", T - (40 - i) * DAY) for i in range(1, 25)]
    w = state(weak + strong)
    assert w.skill.theta[TAG_INDEX["dp"]] < w.skill.theta_global - 50
    dp_row, greedy_row = np.array([CAT.row["10D"]]), np.array([CAT.row["10C"]])
    assert weak_tag_weight(w, CAT, dp_row)[0] > 1.4
    assert weak_tag_weight(w, CAT, greedy_row)[0] == pytest.approx(1.0, abs=0.3)
    d = tag_deficits(w, CAT, dp_row)
    assert not np.isnan(d[0, TAG_INDEX["dp"]]) and np.isnan(d[0, TAG_INDEX["graphs"]])
    no_tags = ProblemCatalog.build([ProblemRecord("1A", 1, "A", 1700, [], None, None)])
    s2 = build_user_state([], [], no_tags, as_of=T, params=PARAMS)
    assert weak_tag_weight(s2, no_tags, np.array([0]))[0] == 1.0
