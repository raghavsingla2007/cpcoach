"""Response models: upcoming contests and the what-if table (PLAN.md §5.8, §6, task 30)."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class ContestOut(BaseModel):
    id: int
    name: str
    division: str | None = Field(description="div1 | div2 | div3 | div4 | div1+2 (from the name).")
    start_time: datetime | None
    duration_s: int
    url: str


class UpcomingContests(BaseModel):
    contests: list[ContestOut]


class WhatIfRow(BaseModel):
    rank: int
    delta: int = Field(description="Estimated change of the displayed rating.")
    new_rating: int = Field(description="Displayed rating after the contest (estimate).")
    beyond_pool: bool = Field(description="The rank exceeds the reference pool (clamped).")


class WhatIf(BaseModel):
    handle: str
    contest: ContestOut
    rating: int = Field(description="Current displayed rating (0 if unrated).")
    effective_rating: int = Field(
        description="Rating used in the calculation (new accounts: displayed + hidden offset)."
    )
    bonus: int = Field(description="New-account bonus included in every delta (0 otherwise).")
    is_estimate: bool = Field(default=True, description="Always true: label the table as such.")
    reference_contest_id: int
    reference_contest_name: str
    reference_division: str
    pool_size: int = Field(description="Participants in the reference pool used.")
    rows: list[WhatIfRow]
    break_even_rank: int | None = Field(
        description="Worst rank with an estimated delta >= 0 (null: no rank breaks even)."
    )
    assumptions: list[str]
