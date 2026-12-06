"""Pydantic v2 models for the Codeforces API objects CPCoach uses.

Field names are snake_case; Codeforces' camelCase keys are mapped via aliases. Unknown fields
are ignored so additive API changes don't break parsing. Timestamps are kept as Unix seconds
(as Codeforces returns them); conversion to ``datetime`` happens at the storage boundary.

Reference: https://codeforces.com/apiHelp/objects
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel


class CFModel(BaseModel):
    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
        extra="ignore",
        frozen=True,
    )


class User(CFModel):
    handle: str
    rating: int | None = None
    max_rating: int | None = None
    rank: str | None = None
    max_rank: str | None = None
    contribution: int = 0
    friend_of_count: int = 0
    last_online_time_seconds: int | None = None
    registration_time_seconds: int | None = None


class Problem(CFModel):
    contest_id: int | None = None
    problemset_name: str | None = None
    index: str
    name: str
    type: str = "PROGRAMMING"
    points: float | None = None
    rating: int | None = None
    tags: tuple[str, ...] = ()


class ProblemStatistics(CFModel):
    contest_id: int | None = None
    index: str
    solved_count: int


class ProblemsetProblems(CFModel):
    problems: tuple[Problem, ...]
    problem_statistics: tuple[ProblemStatistics, ...]


class Member(CFModel):
    handle: str
    name: str | None = None


class Party(CFModel):
    contest_id: int | None = None
    members: tuple[Member, ...] = ()
    participant_type: str
    team_id: int | None = None
    team_name: str | None = None
    ghost: bool = False
    room: int | None = None
    start_time_seconds: int | None = None


class Submission(CFModel):
    id: int
    contest_id: int | None = None
    creation_time_seconds: int
    relative_time_seconds: int
    problem: Problem
    author: Party
    programming_language: str
    # Absent while the submission is still in the queue / being judged.
    verdict: str | None = None
    testset: str | None = None
    passed_test_count: int = 0
    time_consumed_millis: int = 0
    memory_consumed_bytes: int = 0
    points: float | None = None


class RatingChange(CFModel):
    contest_id: int
    contest_name: str
    handle: str
    rank: int
    rating_update_time_seconds: int
    old_rating: int
    new_rating: int


class Contest(CFModel):
    id: int
    name: str
    type: str
    phase: str
    frozen: bool = False
    duration_seconds: int
    start_time_seconds: int | None = None
    relative_time_seconds: int | None = None
