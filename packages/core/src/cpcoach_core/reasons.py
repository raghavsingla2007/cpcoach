"""Human-readable reasons for a recommended problem (PLAN.md §5.7).

Reasons are read from the same point-in-time inputs the ranker used (the candidate's feature row
and the ``UserState``), so they describe *why the problem fits this user now*, never the opaque
model score. Each reason has a machine-readable ``kind`` + ``data`` (for the UI) and a ``text``.

Kinds, in priority order (at most ``MAX_REASONS`` are kept, ``solve_chance`` always last):

* ``upsolve``: from a contest the user took part in;
* ``weak_tag``: a tag of the problem where the user's skill is clearly below their overall
  skill: the deficit ``theta_global - theta_t`` (= minus the tag offset) is at least
  ``WEAK_POINTS`` and ``WEAK_Z`` posterior sds of the offset (``delta_sigma``, the deficit's own
  sd; the sd of theta_t also carries the uncertainty of the overall level, which for users
  with old or near-certain attempts dominates), with >= 1 attempt in the tag:
  "Weak tag dp: θ 1420, 190 ± 60 below your overall 1610";
* ``recent_contest``: the contest started at most ``RECENT_DAYS`` days ago (recency is the
  ranker's strongest signal, see ``ml/reports/eval.md``);
* ``retry``: attempted before without a solve;
* ``stale_tag``: none of the problem's tags practised for ``STALE_DAYS`` days, for a user who
  did practise in the last 30 days (otherwise every problem would say so);
* ``stretch`` / ``consolidate`` / ``level``: the problem rating vs the user's rating (always
  computed; dropped only when the higher-priority reasons fill the list);
* ``solve_chance``: the skill model's estimated chance to solve it *if attempted* (practice or
  upsolve context; always present, last).
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from .features import FEATURE_INDEX
from .problems import TAGS, ProblemCatalog
from .user_state import UserState

MAX_REASONS = 4
WEAK_Z = 1.0
WEAK_POINTS = 50.0
RECENT_DAYS = 30.0
STALE_DAYS = 60.0
STRETCH_POINTS = 150.0
CONSOLIDATE_POINTS = -150.0


@dataclass(frozen=True)
class Reason:
    kind: str
    text: str
    data: dict[str, float | int | str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {"kind": self.kind, "text": self.text, "data": dict(self.data)}


def _f(x: npt.NDArray[np.float32], name: str) -> float:
    return float(x[FEATURE_INDEX[name]])


def reasons_for[P: Hashable](
    state: UserState[P],
    catalog: ProblemCatalog[P],
    row: int,
    x: npt.NDArray[np.float32],
    *,
    contest_names: Mapping[int, str] | None = None,
) -> list[Reason]:
    """Reasons for catalog ``row`` given its feature vector ``x`` (``FEATURE_SPEC`` order)."""
    names = contest_names or {}
    cid = int(catalog.contest_id[row])
    contest = names.get(cid, f"contest {cid}") if cid >= 0 else "the problemset"
    skill = state.skill
    out: list[Reason] = []

    if _f(x, "is_upsolve") > 0:
        out.append(
            Reason("upsolve", f"Upsolve from {contest}, which you took part in",
                   {"contest_id": cid, "contest_name": contest})
        )  # fmt: skip

    tag_idx = np.flatnonzero(catalog.tags[row])
    weak: tuple[float, int] | None = None
    for ti in tag_idx.tolist():
        if skill.n_obs[ti] < 1:
            continue
        deficit = skill.theta_global - float(skill.theta[ti])
        z = deficit / max(float(skill.delta_sigma[ti]), 1e-9)
        if z >= WEAK_Z and deficit >= WEAK_POINTS and (weak is None or z > weak[0]):
            weak = (z, ti)
    if weak is not None:
        t = weak[1]
        theta, sigma = float(skill.theta[t]), float(skill.sigma[t])
        deficit, d_sigma = skill.theta_global - theta, float(skill.delta_sigma[t])
        out.append(
            Reason(
                "weak_tag",
                f"Weak tag {TAGS[t]}: θ {theta:.0f}, {deficit:.0f} ± {d_sigma:.0f} below your "
                f"overall {skill.theta_global:.0f}",
                {"tag": TAGS[t], "theta": round(theta, 1), "sigma": round(sigma, 1),
                 "deficit": round(deficit, 1), "deficit_sigma": round(d_sigma, 1),
                 "theta_global": round(skill.theta_global, 1), "n_obs": int(skill.n_obs[t])},
            )
        )  # fmt: skip

    age = _f(x, "prob_age_days")
    if np.isfinite(age) and age <= RECENT_DAYS:
        days = max(0, int(age))
        when = "today" if days == 0 else f"{days} day{'s' if days != 1 else ''} ago"
        out.append(
            Reason("recent_contest", f"From a recent round: {contest} ({when})",
                   {"contest_id": cid, "contest_name": contest, "days": days})
        )  # fmt: skip

    if _f(x, "prior_failed_attempt") > 0:
        out.append(Reason("retry", "You tried this before without solving it"))

    stale = _f(x, "days_since_tag_practice")
    active = _f(x, "user_subs_30d") > 0
    if active and len(tag_idx) and np.isfinite(stale) and stale >= STALE_DAYS:
        tags = ", ".join(TAGS[t] for t in tag_idx[:3])
        out.append(
            Reason("stale_tag", f"You haven't practised {tags} in {int(stale)} days",
                   {"days": int(stale), "tags": tags})
        )  # fmt: skip

    gap = _f(x, "rating_gap")
    rating = float(catalog.rating[row])
    if np.isfinite(gap) and gap >= STRETCH_POINTS:
        out.append(
            Reason("stretch", f"Stretch: rated {rating:.0f}, {gap:+.0f} vs your {state.rating:.0f}",
                   {"rating": rating, "gap": round(gap, 1)})
        )  # fmt: skip
    elif np.isfinite(gap) and gap <= CONSOLIDATE_POINTS:
        out.append(
            Reason("consolidate",
                   f"Consolidation: rated {rating:.0f}, {gap:+.0f} vs your {state.rating:.0f}",
                   {"rating": rating, "gap": round(gap, 1)})
        )  # fmt: skip
    elif np.isfinite(gap):
        out.append(
            Reason("level", f"At your level: rated {rating:.0f}, {gap:+.0f} vs your "
                   f"{state.rating:.0f}", {"rating": rating, "gap": round(gap, 1)})
        )  # fmt: skip

    p = _f(x, "p_solve")
    chance = Reason(
        "solve_chance",
        f"Est. solve chance if you attempt it: {100 * p:.0f}% (skill model)",
        {"p": round(p, 4)},
    )
    return [*out[: MAX_REASONS - 1], chance]
