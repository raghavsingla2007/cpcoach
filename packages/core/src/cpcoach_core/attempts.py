"""Attempt construction: the shared unit of analysis (PLAN.md §5.1).

An **attempt** is one (handle, problem, context) group of submissions, with

* ``solved``: any submission in the group is ``OK``;
* ``first_submit_at``: the group's earliest submission;
* ``solved_at``: the first ``OK`` (``None`` if unsolved);
* ``n_wrong_before_ac``: judged non-``OK`` submissions before the first ``OK`` (all of them
  if unsolved). Compilation errors, ``SKIPPED`` and still-in-queue submissions do not count,
  matching Codeforces' own penalty rules.

**Context** comes from the Codeforces ``participantType``:

=====================  =============================================================
participantType        context
=====================  =============================================================
CONTESTANT             ``contest``
OUT_OF_COMPETITION     ``contest`` (unofficial, but during the live contest)
VIRTUAL                ``virtual``
PRACTICE               ``upsolve`` if the user had *already* taken part in that contest
                       (a contest or virtual submission there, at or before this one);
                       otherwise ``practice``
MANAGER / other        ignored
=====================  =============================================================

The "already" rule keeps attempts **point-in-time**: attempts built from the submissions up to
T never change when later submissions are appended (a virtual run in 2025 does not turn a
2023 practice submission into an upsolve). ``build_attempts(..., as_of=T)`` applies the cutoff.

Contest problems are *assigned*; practice, virtual and upsolve problems are *chosen*, which is
what the recommender learns from (``CHOSEN_CONTEXTS``).

This module is used by both ``ml/`` (snapshot rows) and ``apps/api`` (Postgres rows), which is
why the inputs are a minimal, storage-agnostic ``SubmissionRecord``.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from enum import StrEnum


class AttemptContext(StrEnum):
    CONTEST = "contest"
    PRACTICE = "practice"
    VIRTUAL = "virtual"
    UPSOLVE = "upsolve"


CHOSEN_CONTEXTS = frozenset(
    {AttemptContext.PRACTICE, AttemptContext.VIRTUAL, AttemptContext.UPSOLVE}
)

OK = "OK"
# Verdicts that are neither a solve nor a wrong try (Codeforces does not penalise them).
NOT_COUNTED_VERDICTS = frozenset({"COMPILATION_ERROR", "SKIPPED", "TESTING"})

_LIVE_TYPES = frozenset({"CONTESTANT", "OUT_OF_COMPETITION"})
_VIRTUAL = "VIRTUAL"
_PRACTICE = "PRACTICE"


@dataclass(frozen=True, slots=True)
class SubmissionRecord[P: Hashable]:
    """The fields of one Codeforces submission that attempts depend on.

    ``problem`` is any hashable problem identifier (``"1234A"`` in ML, ``problems.id`` in the
    API). ``contest_id`` is the submission's contest (``None`` for problemset-only problems).
    ``verdict`` is ``None`` while the submission is still in the queue.
    """

    id: int
    problem: P
    contest_id: int | None
    created_at: int  # Unix seconds
    participant_type: str
    verdict: str | None


@dataclass(frozen=True, slots=True)
class Attempt[P: Hashable]:
    problem: P
    context: AttemptContext
    contest_id: int | None
    first_submit_at: int
    solved_at: int | None
    n_wrong_before_ac: int
    n_submissions: int

    @property
    def solved(self) -> bool:
        return self.solved_at is not None

    @property
    def is_chosen(self) -> bool:
        """Practice, virtual or upsolve: the user picked the problem (recommender signal)."""
        return self.context in CHOSEN_CONTEXTS


def is_wrong(verdict: str | None) -> bool:
    """A judged, non-accepted submission that counts as a wrong try."""
    return verdict is not None and verdict != OK and verdict not in NOT_COUNTED_VERDICTS


@dataclass(slots=True)
class _Group:
    contest_id: int | None
    first_submit_at: int
    solved_at: int | None = None
    n_wrong_before_ac: int = 0
    n_submissions: int = 0


def build_attempts[P: Hashable](
    submissions: Iterable[SubmissionRecord[P]], *, as_of: int | None = None
) -> list[Attempt[P]]:
    """Group **one handle's** submissions into attempts.

    ``as_of``: only submissions created at or before this Unix time are used (point-in-time
    view for an anchor T). Input order does not matter; output is ordered by
    ``first_submit_at``, ties by first submission id.
    """
    subs = sorted(
        (s for s in submissions if as_of is None or s.created_at <= as_of),
        key=lambda s: (s.created_at, s.id),
    )

    # First time the user took part (contest or virtual) in each contest.
    participated_at: dict[int, int] = {}
    for s in subs:
        if s.contest_id is not None and (
            s.participant_type in _LIVE_TYPES or s.participant_type == _VIRTUAL
        ):
            participated_at.setdefault(s.contest_id, s.created_at)

    groups: dict[tuple[P, AttemptContext], _Group] = {}
    for s in subs:
        context = _context(s, participated_at)
        if context is None:
            continue
        g = groups.get((s.problem, context))
        if g is None:
            g = groups[(s.problem, context)] = _Group(s.contest_id, s.created_at)
        g.n_submissions += 1
        if g.solved_at is not None:
            continue  # after the first AC nothing changes the attempt's outcome
        if s.verdict == OK:
            g.solved_at = s.created_at
        elif is_wrong(s.verdict):
            g.n_wrong_before_ac += 1

    # dicts keep insertion order = order of each group's first submission.
    return [
        Attempt(
            problem=problem,
            context=context,
            contest_id=g.contest_id,
            first_submit_at=g.first_submit_at,
            solved_at=g.solved_at,
            n_wrong_before_ac=g.n_wrong_before_ac,
            n_submissions=g.n_submissions,
        )
        for (problem, context), g in groups.items()
    ]


def _context[P: Hashable](
    s: SubmissionRecord[P], participated_at: dict[int, int]
) -> AttemptContext | None:
    ptype = s.participant_type
    if ptype in _LIVE_TYPES:
        return AttemptContext.CONTEST
    if ptype == _VIRTUAL:
        return AttemptContext.VIRTUAL
    if ptype == _PRACTICE:
        started = participated_at.get(s.contest_id) if s.contest_id is not None else None
        if started is not None and started <= s.created_at:
            return AttemptContext.UPSOLVE
        return AttemptContext.PRACTICE
    return None  # MANAGER and any future types
