from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends

from .. import __version__
from ..config import Settings, get_settings
from ..db.session import ping
from ..deps import EngineDep
from ..schemas.health import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health(
    settings: Annotated[Settings, Depends(get_settings)], engine: EngineDep
) -> HealthResponse:
    """Liveness + DB ping. ``model_version`` is added in task 28."""
    db: Literal["ok", "unavailable", "not_configured"] = "not_configured"
    if engine is not None:
        db = "ok" if await ping(engine) else "unavailable"
    return HealthResponse(status="ok", version=__version__, git_sha=settings.git_sha, db=db)
