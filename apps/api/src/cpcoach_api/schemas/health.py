from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    # Liveness: always "ok" while the process serves requests. A database or Codeforces outage
    # is reported in the fields below, not as a failing health check (Render would restart the
    # instance, which cannot fix Neon or Codeforces).
    status: Literal["ok"]
    version: str
    git_sha: str
    db: Literal["ok", "unavailable", "not_configured"] = Field(
        description="Result of a `SELECT 1` ping (5 s timeout)."
    )
    cf_last_ok_at: datetime | None = Field(
        description="Time of this process's last successful Codeforces call (null: none yet)."
    )
    model_version: str = Field(description="Loaded model bundle (snapshot + metadata hash).")
    gate_passed: bool = Field(description="False: recommendations fall back to B2.")
