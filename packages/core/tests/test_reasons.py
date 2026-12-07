"""``core.reasons``: reasons come from the feature row and the user state, never the score."""

from __future__ import annotations

import numpy as np

from cpcoach_core.attempts import SubmissionRecord
from cpcoach_core.features import FEATURE_INDEX, build_features
from cpcoach_core.problems import TAG_INDEX, ProblemCatalog, ProblemRecord
from cpcoach_core.rating_history import RatingChangeRecord
from cpcoach_core.reasons import MAX_REASONS, reasons_for
from cpcoach_core.skill import SkillParams
from cpcoach_core.user_state import UserState, build_user_state

DAY = 86_400
T = 1_790_000_000
PARAMS = SkillParams(tau=300.0, h_days=90.0, b_ctx=(0.75, 2.98, 0.44, 2.9), tau_global=500.0)


def catalog() -> ProblemCatalog[str]:
    recs = [
        ProblemRecord(f"{c}{i}", c, i, 1200 + 200 * k, [tag], f"Round {c} (Div. 2)",
                      T - (200 - c) * DAY)
        for c in range(1, 60)
        for k, (i, tag) in enumerate(zip("ABCD", ("dp", "greedy", "math", "graphs"), strict=True))
    ]  # fmt: skip
    recs.append(
        ProblemRecord("199A", 199, "A", 1500, ["greedy"], "Round 199 (Div. 2)", T - 5 * DAY)
    )
    return ProblemCatalog.build(recs)


def state(cat: ProblemCatalog[str]) -> UserState[str]:
    subs: list[SubmissionRecord[str]] = []
    sid = 1
    for c in range(1, 50):  # fails every dp problem, solves greedy/math; graphs never touched
        t = T - (150 - c) * DAY
        for i, verdict in (("A", "WRONG_ANSWER"), ("B", "OK"), ("C", "OK")):
            subs.append(SubmissionRecord(sid, f"{c}{i}", c, t + sid, "PRACTICE", verdict))
            sid += 1
    subs.append(SubmissionRecord(sid, "55B", 55, T - 30 * DAY, "CONTESTANT", "OK"))  # took part
    changes = [RatingChangeRecord(55, T - 30 * DAY, 1500, 1600)]
    return build_user_state(subs, changes, cat, as_of=T, params=PARAMS)


def reasons(cat: ProblemCatalog[str], st: UserState[str], key: str) -> list[str]:
    row = cat.row[key]
    x = build_features(st, cat, np.array([row]), np.zeros(len(cat), dtype=np.int64))[0]
    out = reasons_for(st, cat, row, x, contest_names={55: "Round 55", 199: "Round 199"})
    assert 1 <= len(out) <= MAX_REASONS and out[-1].kind == "solve_chance"
    assert out[-1].data["p"] == round(float(x[FEATURE_INDEX["p_solve"]]), 4)
    return [r.kind for r in out]


def test_reasons_kinds() -> None:
    cat = catalog()
    st = state(cat)
    assert "weak_tag" in reasons(cat, st, "52A")  # dp: failed 49 times
    assert "upsolve" in reasons(cat, st, "55D")
    assert "retry" in reasons(cat, st, "10A")  # attempted, unsolved
    assert "recent_contest" in reasons(cat, st, "199A")
    graphs = reasons(cat, st, "50D")  # graphs, rated 1800 (+200)
    assert "stretch" in graphs
    assert "weak_tag" not in graphs  # never attempted: shrinkage keeps it at the global skill
    assert "level" in reasons(cat, st, "57C")  # math 1600 = R_u


def test_stale_tag_only_for_recently_active_users() -> None:
    cat = catalog()
    st = state(cat)  # last practice ~101 days before T: inactive, so no stale_tag noise
    assert "stale_tag" not in reasons(cat, st, "52A")  # dp, last practised 101 days ago
    row = cat.row["52A"]
    x = build_features(st, cat, np.array([row]), np.zeros(len(cat), dtype=np.int64))[0]
    x[FEATURE_INDEX["user_subs_30d"]] = 5.0  # same user, but active this month
    assert "stale_tag" in [r.kind for r in reasons_for(st, cat, row, x)]


def test_solve_chance_says_if_attempted() -> None:
    cat = catalog()
    st = state(cat)
    row = cat.row["50D"]
    x = build_features(st, cat, np.array([row]), np.zeros(len(cat), dtype=np.int64))[0]
    assert reasons_for(st, cat, row, x)[-1].text.startswith("Est. solve chance if you attempt it")


def test_weak_tag_text_and_data() -> None:
    cat = catalog()
    st = state(cat)
    row = cat.row["52A"]
    x = build_features(st, cat, np.array([row]), np.zeros(len(cat), dtype=np.int64))[0]
    weak = next(r for r in reasons_for(st, cat, row, x) if r.kind == "weak_tag")
    assert weak.data["tag"] == "dp"
    assert weak.text.startswith("Weak tag dp: θ ")
    assert float(weak.data["theta"]) < float(weak.data["theta_global"])
    # deficit = theta_global - theta_t = -delta_t, so its sd is the offset's sd.
    i = TAG_INDEX["dp"]
    assert float(weak.data["deficit_sigma"]) == round(float(st.skill.delta_sigma[i]), 1)
    assert float(weak.data["deficit"]) >= float(weak.data["deficit_sigma"])
    assert weak.to_dict()["kind"] == "weak_tag"
