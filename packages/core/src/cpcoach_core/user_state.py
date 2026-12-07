"""A user's point-in-time state at an anchor T (PLAN.md §5.3-§5.4).

``build_user_state`` is the single entry point used offline (T = anchor, snapshot data) and
online (T = now, Postgres data): it builds the attempts **as of T**, the rating history, the
skill fit, and per-catalog-row lookups that candidates, baselines and features read. Nothing
dated after T can influence it (the leakage test checks this by appending later rows).
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .attempts import Attempt, AttemptContext, SubmissionRecord, build_attempts
from .problems import ProblemCatalog
from .rating_history import RatingChangeRecord, RatingHistory
from .skill import SkillFit, SkillParams, build_observations, fit_skill

NEVER = np.iinfo(np.int64).min  # "no such event" in the per-row time arrays
_PARTICIPATION = frozenset({AttemptContext.CONTEST, AttemptContext.VIRTUAL})


@dataclass(frozen=True)
class UserState[P: Hashable]:
    as_of: int
    rating: float  # R_u: effective rating as of T; if unrated, the skill model's estimate
    rated: bool
    history: RatingHistory
    submissions_at: npt.NDArray[np.int64]  # times of submissions <= T, sorted
    attempts: list[Attempt[P]]  # built as of T
    skill: SkillFit
    # Per catalog row (len(catalog)):
    solved: npt.NDArray[np.bool_]  # solved at or before T (any context)
    last_submit_at: npt.NDArray[np.int64]  # latest submission at or before T, or NEVER
    failed: npt.NDArray[np.bool_]  # attempted and not solved by T
    upsolve: npt.NDArray[np.bool_]  # from a contest the user took part in (contest/virtual)


def build_user_state[P: Hashable](
    submissions: Iterable[SubmissionRecord[P]],
    rating_changes: Iterable[RatingChangeRecord],
    catalog: ProblemCatalog[P],
    *,
    as_of: int,
    params: SkillParams,
) -> UserState[P]:
    subs = [s for s in submissions if s.created_at <= as_of]
    attempts = build_attempts(subs, as_of=as_of)
    # Only rating changes published by T exist at T (the history queries are as-of anyway;
    # filtering here also keeps "new account" detection point-in-time).
    history = RatingHistory.build(c for c in rating_changes if c.rated_at <= as_of)
    rating = history.rating_at(as_of)
    obs = build_observations(attempts, catalog, history, as_of=as_of)
    skill = fit_skill(obs, as_of=as_of, rating=rating, params=params)

    n = len(catalog)
    solved = np.zeros(n, dtype=np.bool_)
    attempted = np.zeros(n, dtype=np.bool_)
    participated: set[int] = set()
    rows = catalog.rows_of(a.problem for a in attempts)
    for a, r in zip(attempts, rows, strict=True):
        if a.context in _PARTICIPATION and a.contest_id is not None:
            participated.add(a.contest_id)
        if r < 0:
            continue
        attempted[r] = True
        solved[r] |= a.solved
    last = np.full(n, NEVER, dtype=np.int64)
    sub_rows = catalog.rows_of(s.problem for s in subs)
    known = sub_rows >= 0
    np.maximum.at(last, sub_rows[known], np.array([s.created_at for s in subs], np.int64)[known])
    upsolve = np.isin(catalog.contest_id, np.fromiter(participated, dtype=np.int64))
    return UserState(
        as_of=as_of,
        rating=rating if rating is not None else skill.theta_global,
        rated=rating is not None,
        history=history,
        submissions_at=np.sort(np.array([s.created_at for s in subs], dtype=np.int64)),
        attempts=attempts,
        skill=skill,
        solved=solved,
        last_submit_at=last,
        failed=attempted & ~solved,
        upsolve=upsolve,
    )
