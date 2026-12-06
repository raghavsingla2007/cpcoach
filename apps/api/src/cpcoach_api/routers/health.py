from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from .. import __version__
from ..config import Settings, get_settings
from ..schemas.health import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health(settings: Annotated[Settings, Depends(get_settings)]) -> HealthResponse:
    """Liveness. DB ping, model version and ``cf_last_ok_at`` are added in later tasks."""
    return HealthResponse(status="ok", version=__version__, git_sha=settings.git_sha)
