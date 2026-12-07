from __future__ import annotations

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
    # TODO(task 11): cf_last_ok_at, time of the API's last successful Codeforces call.
    # TODO(task 28): model_version, from the loaded bundle's metadata.json.
