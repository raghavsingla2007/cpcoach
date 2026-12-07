"""core.attempts: contexts, counting rules and the point-in-time property (PLAN.md §5.1)."""

from __future__ import annotations

import random

import pytest

from cpcoach_core.attempts import (
    CHOSEN_CONTEXTS,
    Attempt,
    AttemptContext,
    SubmissionRecord,
    build_attempts,
    is_wrong,
)

C, P, V, U = (
    AttemptContext.CONTEST,
    AttemptContext.PRACTICE,
    AttemptContext.VIRTUAL,
    AttemptContext.UPSOLVE,
)
H = 3600
_ids = iter(range(1, 1_000_000))


def sub(
    t: int,
    problem: str = "100A",
    ptype: str = "PRACTICE",
    verdict: str | None = "OK",
    *,
    contest: int | None = None,
    sid: int | None = None,
) -> SubmissionRecord[str]:
    if contest is None and problem[:1].isdigit():
        contest = int("".join(ch for ch in problem if ch.isdigit()))
    return SubmissionRecord(
        id=sid if sid is not None else next(_ids),
        problem=problem,
        contest_id=contest,
        created_at=t,
        participant_type=ptype,
        verdict=verdict,
    )


def by_key(attempts: list[Attempt[str]]) -> dict[tuple[str, AttemptContext], Attempt[str]]:
    out = {(a.problem, a.context): a for a in attempts}
    assert len(out) == len(attempts), "one attempt per (problem, context)"
    return out


# ----------------------------------------------------------------------------- contexts
@pytest.mark.parametrize(
    ("ptype", "context"),
    [("CONTESTANT", C), ("OUT_OF_COMPETITION", C), ("VIRTUAL", V), ("PRACTICE", P)],
)
def test_context_from_participant_type(ptype: str, context: AttemptContext) -> None:
    [a] = build_attempts([sub(10, ptype=ptype)])
    assert a.context is context


def test_manager_and_unknown_types_are_ignored() -> None:
    assert build_attempts([sub(1, ptype="MANAGER"), sub(2, ptype="SOMETHING_NEW")]) == []


def test_practice_after_contest_participation_is_upsolve() -> None:
    attempts = build_attempts(
        [
            sub(10, "100A", "CONTESTANT", "OK"),
            sub(20, "100B", "CONTESTANT", "WRONG_ANSWER"),
            sub(5 * H, "100B", "PRACTICE", "OK"),  # same problem, after the round
            sub(6 * H, "100C", "PRACTICE", "OK"),  # never tried in the round: still upsolve
            sub(7 * H, "200A", "PRACTICE", "OK"),  # another contest: plain practice
        ]
    )
    ctx = {(a.problem, a.context) for a in attempts}
    assert ctx == {("100A", C), ("100B", C), ("100B", U), ("100C", U), ("200A", P)}


def test_out_of_competition_and_virtual_count_as_taking_part() -> None:
    attempts = build_attempts(
        [
            sub(10, "100A", "OUT_OF_COMPETITION", "WRONG_ANSWER"),
            sub(H, "100A", "PRACTICE", "OK"),
            sub(20, "200A", "VIRTUAL", "WRONG_ANSWER"),
            sub(H, "200B", "PRACTICE", "OK"),
        ]
    )
    k = by_key(attempts)
    assert ("100A", U) in k and ("200B", U) in k


def test_practice_before_a_later_virtual_stays_practice() -> None:
    """Point-in-time: a later virtual must not relabel earlier practice as upsolve."""
    attempts = build_attempts(
        [
            sub(10, "100A", "PRACTICE", "WRONG_ANSWER"),
            sub(1000, "100B", "VIRTUAL", "OK"),
            sub(2000, "100A", "PRACTICE", "OK"),
        ]
    )
    k = by_key(attempts)
    assert k[("100A", P)].n_submissions == 1 and not k[("100A", P)].solved
    assert k[("100A", U)].solved_at == 2000
    assert k[("100B", V)].solved


def test_practice_without_contest_id_is_practice() -> None:
    attempts = build_attempts(
        [sub(1, "acmsguru/100", "PRACTICE", "OK", contest=None)]  # problemset-only problem
    )
    assert attempts[0].context is P and attempts[0].contest_id is None


def test_same_problem_in_several_contexts_gives_separate_attempts() -> None:
    attempts = build_attempts(
        [
            sub(10, "100A", "CONTESTANT", "WRONG_ANSWER"),
            sub(H, "100A", "PRACTICE", "OK"),
            sub(2 * H, "100A", "VIRTUAL", "OK"),
        ]
    )
    assert [(a.problem, a.context) for a in attempts] == [("100A", C), ("100A", U), ("100A", V)]


# ----------------------------------------------------------------------------- counting
def test_solved_and_wrong_counts() -> None:
    [a] = build_attempts(
        [
            sub(1, verdict="WRONG_ANSWER"),
            sub(2, verdict="TIME_LIMIT_EXCEEDED"),
            sub(3, verdict="COMPILATION_ERROR"),  # not counted
            sub(4, verdict="RUNTIME_ERROR"),
            sub(5, verdict="OK"),
            sub(6, verdict="WRONG_ANSWER"),  # after AC: ignored
            sub(7, verdict="OK"),
        ]
    )
    assert a.solved and a.solved_at == 5
    assert a.n_wrong_before_ac == 3
    assert a.first_submit_at == 1
    assert a.n_submissions == 7


def test_unsolved_counts_every_wrong_try() -> None:
    [a] = build_attempts(
        [sub(1, verdict="WRONG_ANSWER"), sub(2, verdict="CHALLENGED"), sub(3, verdict=None)]
    )
    assert not a.solved and a.solved_at is None
    assert a.n_wrong_before_ac == 2  # hacked counts; in-queue does not
    assert a.n_submissions == 3


def test_attempt_with_only_ignored_verdicts() -> None:
    [a] = build_attempts([sub(1, verdict="COMPILATION_ERROR"), sub(2, verdict="SKIPPED")])
    assert (a.solved, a.n_wrong_before_ac, a.first_submit_at) == (False, 0, 1)


@pytest.mark.parametrize(
    ("verdict", "wrong"),
    [
        ("OK", False),
        (None, False),
        ("TESTING", False),
        ("COMPILATION_ERROR", False),
        ("SKIPPED", False),
        ("WRONG_ANSWER", True),
        ("PARTIAL", True),
        ("CHALLENGED", True),
        ("MEMORY_LIMIT_EXCEEDED", True),
        ("IDLENESS_LIMIT_EXCEEDED", True),
    ],
)
def test_is_wrong(verdict: str | None, wrong: bool) -> None:
    assert is_wrong(verdict) is wrong


def test_input_order_does_not_matter_and_ties_break_by_id() -> None:
    subs = [
        sub(5, verdict="OK", sid=11),
        sub(5, verdict="WRONG_ANSWER", sid=10),  # same second, lower id: judged first
        sub(9, "100B", verdict="OK", sid=12),
    ]
    a = build_attempts(subs)
    b = build_attempts(list(reversed(subs)))
    assert a == b
    assert a[0].n_wrong_before_ac == 1 and a[0].solved_at == 5
    assert [x.problem for x in a] == ["100A", "100B"]  # ordered by first submission


def test_attempt_properties() -> None:
    attempts = build_attempts(
        [sub(1, "100A", "CONTESTANT", "OK"), sub(H, "100B", "PRACTICE", "WRONG_ANSWER")]
    )
    k = by_key(attempts)
    assert not k[("100A", C)].is_chosen
    assert k[("100B", U)].is_chosen and not k[("100B", U)].solved
    assert {P, V, U} == CHOSEN_CONTEXTS
    assert k[("100A", C)].contest_id == 100


def test_generic_problem_ids_work_with_ints() -> None:
    def rec(sid: int, problem: int, t: int, ptype: str) -> SubmissionRecord[int]:
        return SubmissionRecord(
            id=sid,
            problem=problem,
            contest_id=7,
            created_at=t,
            participant_type=ptype,
            verdict="OK",
        )

    subs = [rec(1, 42, 1, "CONTESTANT"), rec(2, 43, 99, "PRACTICE")]
    attempts: list[Attempt[int]] = build_attempts(subs)
    assert [(a.problem, a.context) for a in attempts] == [(42, C), (43, U)]


def test_empty_input() -> None:
    assert build_attempts([]) == []


# ----------------------------------------------------------------------------- as_of
def test_as_of_cuts_off_later_submissions() -> None:
    subs = [
        sub(10, verdict="WRONG_ANSWER"),
        sub(20, verdict="OK"),
        sub(30, "100B", verdict="OK"),
    ]
    [a] = build_attempts(subs, as_of=15)
    assert not a.solved and a.n_wrong_before_ac == 1
    at_20 = build_attempts(subs, as_of=20)  # inclusive
    assert at_20[0].solved_at == 20 and len(at_20) == 1


def _random_history(rng: random.Random, n: int) -> list[SubmissionRecord[str]]:
    ptypes = ["CONTESTANT", "OUT_OF_COMPETITION", "VIRTUAL", "PRACTICE", "PRACTICE", "MANAGER"]
    verdicts = ["OK", "WRONG_ANSWER", "COMPILATION_ERROR", "TIME_LIMIT_EXCEEDED", None, "SKIPPED"]
    out = []
    for i in range(n):
        contest = rng.randint(1, 6)
        out.append(
            SubmissionRecord(
                id=i,
                problem=f"{contest}{rng.choice('ABC')}",
                contest_id=contest,
                created_at=rng.randint(0, 1000),
                participant_type=rng.choice(ptypes),
                verdict=rng.choice(verdicts),
            )
        )
    return out


@pytest.mark.parametrize("seed", range(25))
def test_point_in_time_attempts_ignore_the_future(seed: int) -> None:
    """Attempts as of T are identical whether or not submissions after T exist, and equal
    to the attempts built from only the past (the leakage guarantee of PLAN.md §8)."""
    rng = random.Random(seed)
    history = _random_history(rng, 120)
    for t in (0, 100, 500, 999, 1000):
        past = [s for s in history if s.created_at <= t]
        full = build_attempts(history, as_of=t)
        assert full == build_attempts(past)
        for a in full:
            assert a.first_submit_at <= t
            assert a.solved_at is None or a.first_submit_at <= a.solved_at <= t
            assert a.n_wrong_before_ac <= a.n_submissions


@pytest.mark.parametrize("seed", range(10))
def test_every_relevant_submission_lands_in_exactly_one_attempt(seed: int) -> None:
    history = _random_history(random.Random(seed), 200)
    attempts = build_attempts(history)
    relevant = [s for s in history if s.participant_type != "MANAGER"]
    assert sum(a.n_submissions for a in attempts) == len(relevant)
    solved_problems = {s.problem for s in relevant if s.verdict == "OK"}
    assert {a.problem for a in attempts if a.solved} == solved_problems
