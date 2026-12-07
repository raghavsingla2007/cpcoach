"""``/handles/{h}/analytics/*`` (PLAN.md §6). Thin: the logic is in services/analytics.py."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request

from ..deps import HandlePath
from ..errors import APIError
from ..schemas.analytics import Overview, RatingHistory, TagMatrix, Upsolve
from ..services.analytics import AnalyticsService

router = APIRouter(prefix="/handles/{handle}/analytics", tags=["analytics"])

_ERRORS: dict[int | str, dict[str, object]] = {
    404: {"description": "`not_synced`: call `POST /handles/{h}/sync` first"},
}


def get_analytics_service(request: Request) -> AnalyticsService:
    service: AnalyticsService | None = getattr(request.app.state, "analytics", None)
    if service is None:
        raise APIError(503, "db_not_configured", "The database is not configured.")
    return service


ServiceDep = Annotated[AnalyticsService, Depends(get_analytics_service)]


@router.get("/overview", response_model=Overview, responses=_ERRORS)
async def overview(handle: HandlePath, service: ServiceDep) -> Overview:
    """Solved counts, solve rates (overall and by context), streaks, and daily activity over
    the last 365 UTC days."""
    return await service.overview(handle)


@router.get("/tags", response_model=TagMatrix, responses=_ERRORS)
async def tags(
    handle: HandlePath,
    service: ServiceDep,
    band: Annotated[
        int,
        Query(ge=100, le=1000, multiple_of=100, description="Rating band width (points)."),
    ] = 200,
) -> TagMatrix:
    """Tag x problem-rating-band matrix of attempts, solves and solve rate."""
    return await service.tags(handle, band)


@router.get("/rating-history", response_model=RatingHistory, responses=_ERRORS)
async def rating_history(handle: HandlePath, service: ServiceDep) -> RatingHistory:
    """Rating after each rated contest, oldest first."""
    return await service.rating_history(handle)


@router.get("/upsolve", response_model=Upsolve, responses=_ERRORS)
async def upsolve(
    handle: HandlePath,
    service: ServiceDep,
    limit: Annotated[int, Query(ge=1, le=100, description="Problems to return.")] = 30,
) -> Upsolve:
    """Unsolved problems from the handle's contests that are within reach, plus the upsolve
    rate (contest misses solved later)."""
    return await service.upsolve(handle, limit)
