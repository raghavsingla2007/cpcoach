from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request

from .. import __version__
from ..config import Settings, get_settings
from ..db.session import ping
from ..deps import CFDep, EngineDep
from ..schemas.health import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    engine: EngineDep,
    cf: CFDep,
) -> HealthResponse:
    """Liveness, DB ping, the last successful Codeforces call and the loaded model version."""
    db: Literal["ok", "unavailable", "not_configured"] = "not_configured"
    if engine is not None:
        db = "ok" if await ping(engine) else "unavailable"
    return HealthResponse(
        status="ok",
        version=__version__,
        git_sha=settings.git_sha,
        db=db,
        cf_last_ok_at=cf.last_ok_at,
        model_version=request.app.state.model.version,
        gate_passed=request.app.state.model.bundle.gate_passed,
    )
