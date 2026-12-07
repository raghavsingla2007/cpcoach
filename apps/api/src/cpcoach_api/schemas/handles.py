from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class HandleCountsOut(BaseModel):
    submissions: int
    attempts: int
    solved_problems: int
    rating_changes: int


class HandleProfile(BaseModel):
    handle: str = Field(description="Codeforces' canonical spelling of the handle.")
    rating: int | None
    max_rating: int | None
    rank: str | None
    contest_count: int
    last_synced_at: datetime
    stale: bool = Field(
        description="True when the data is older than 1 hour: the web app then calls POST /sync."
    )
    counts: HandleCountsOut


class SyncSummary(BaseModel):
    status: Literal["synced", "fresh"] = Field(
        description="`fresh`: synced less than 5 minutes ago, returned without calling Codeforces."
    )
    first_sync: bool
    new_submissions: int
    cf_calls: int
    duration_ms: int
    profile: HandleProfile
