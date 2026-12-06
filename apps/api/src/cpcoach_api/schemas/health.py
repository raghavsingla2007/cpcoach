from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    git_sha: str
    # Not faked; added when the parts exist (PLAN.md §6 "GET /health"):
    # TODO(task 10): db, the result of a DB ping.
    # TODO(task 11): cf_last_ok_at, time of the API's last successful Codeforces call.
    # TODO(task 28): model_version, from the loaded bundle's metadata.json.
