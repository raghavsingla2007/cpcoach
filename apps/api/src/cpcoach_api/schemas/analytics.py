"""Response models for ``/handles/{h}/analytics/*`` (PLAN.md §6).

Solve rates are computed over **attempts** (PLAN.md §5.1: one handle x problem x context group),
so a problem missed in a contest and upsolved later counts as one failed and one solved attempt.
Problem-level counts are given alongside where useful. Days are UTC calendar days.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field

AttemptContextName = Literal["contest", "practice", "virtual", "upsolve"]


def rate(solved: int, total: int) -> float | None:
    return None if total == 0 else round(solved / total, 4)


# ----------------------------------------------------------------------------- overview
class SubmissionStats(BaseModel):
    total: int
    accepted: int
    first_at: datetime | None
    last_at: datetime | None


class ProblemStats(BaseModel):
    attempted: int = Field(description="Distinct problems with at least one counted attempt.")
    solved: int = Field(description="Distinct problems solved in any context.")
    solve_rate: float | None = Field(description="solved / attempted (null: nothing attempted).")
    solved_last_30d: int = Field(description="Problems first solved in the last 30 days.")
    hardest_solved_rating: int | None
    avg_solved_rating: float | None = Field(description="Mean rating of rated solved problems.")


class AttemptStats(BaseModel):
    total: int
    solved: int
    solve_rate: float | None


class ContextStats(BaseModel):
    context: AttemptContextName
    attempts: int
    solved: int
    solve_rate: float | None


class Streak(BaseModel):
    current: int = Field(
        description="Consecutive UTC days with an accepted submission, ending today or "
        "yesterday (a streak is not broken until a whole day passes without one)."
    )
    longest: int
    last_active_on: date | None = Field(description="Last UTC day with an accepted submission.")


class ActivityDay(BaseModel):
    date: date
    submissions: int
    accepted: int


class Overview(BaseModel):
    handle: str
    as_of: datetime
    submissions: SubmissionStats
    problems: ProblemStats
    attempts: AttemptStats
    by_context: list[ContextStats] = Field(description="Only contexts with attempts.")
    streak: Streak
    activity_days: int = Field(description="Window of `activity`, in days (today included).")
    activity: list[ActivityDay] = Field(
        description="Days with at least one submission in the window, oldest first."
    )


# ----------------------------------------------------------------------------- tags
_EXPECTED = (
    "Solve rate the skill model expects for these attempts from the handle's overall level "
    "(rating at the time + global offset + context bias, no per-tag offsets), i.e. the mean "
    "in-sample P(solve). Null for unrated problems or when it cannot be computed."
)


class TagCell(BaseModel):
    band_start: int | None = Field(description="Problem-rating band start; null = unrated.")
    attempts: int
    solved: int
    solve_rate: float | None
    expected_rate: float | None = Field(default=None, description=_EXPECTED)


class TagRow(BaseModel):
    tag: str
    attempts: int
    solved: int
    solve_rate: float | None
    expected_rate: float | None = Field(
        default=None, description="Over the row's attempts on rated problems. " + _EXPECTED
    )
    cells: list[TagCell] = Field(description="Non-empty bands only, in `bands` order.")


class TagMatrix(BaseModel):
    handle: str
    band: int = Field(description="Band width in rating points.")
    bands: list[TagCell] = Field(
        description="Column totals over all attempts (each attempt once, tagged or not), "
        "ascending, with the unrated band (null) last."
    )
    tags: list[TagRow] = Field(
        description="Rows sorted by attempts (desc). A problem with several tags counts in "
        "each; Codeforces' meta tags (`*special`) are excluded."
    )


# ----------------------------------------------------------------------------- rating history
class RatingPointOut(BaseModel):
    contest_id: int
    contest_name: str | None
    rank: int
    old_rating: int
    new_rating: int
    delta: int
    rated_at: datetime


class RatingHistory(BaseModel):
    handle: str
    current: int | None = Field(description="Rating after the last rated contest.")
    max: int | None
    min: int | None = Field(description="Lowest rating after a contest.")
    contests: int
    points: list[RatingPointOut] = Field(description="Oldest first.")


# ----------------------------------------------------------------------------- upsolve
class UpsolveProblemOut(BaseModel):
    contest_id: int
    index: str
    name: str
    rating: int | None
    tags: list[str]
    contest_name: str | None
    participated_at: datetime
    tried: bool = Field(description="Attempted during the contest (live or virtual).")
    url: str


class UpsolveStatsOut(BaseModel):
    missed: int = Field(description="Problems attempted in a contest but not solved there.")
    upsolved: int = Field(description="Missed problems solved later.")
    upsolve_rate: float | None


class Upsolve(BaseModel):
    handle: str
    max_problem_rating: int = Field(
        description="'Within reach' ceiling: the handle's rating (1200 if unrated, floor 800) "
        "+ 300. Problems tried during the contest are listed regardless."
    )
    stats: UpsolveStatsOut
    total: int = Field(description="Matching problems before `limit`.")
    problems: list[UpsolveProblemOut] = Field(
        description="Tried-in-contest first, then most recent contest, then easiest."
    )
