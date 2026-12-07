"""``/handles/{h}/skills`` and ``/handles/{h}/recommendations`` (PLAN.md §6). Thin: the logic is
in services/recommender.py."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request

from ..deps import HandlePath
from ..errors import APIError
from ..schemas.recommendations import Recommendations, Skills, Strategy
from ..services.recommender import RecommenderService

router = APIRouter(prefix="/handles/{handle}", tags=["recommendations"])

_ERRORS: dict[int | str, dict[str, object]] = {
    404: {"description": "`not_synced`: call `POST /handles/{h}/sync` first"},
}


def get_recommender(request: Request) -> RecommenderService:
    service: RecommenderService | None = getattr(request.app.state, "recommender", None)
    if service is None:
        raise APIError(503, "db_not_configured", "The database is not configured.")
    return service


RecommenderDep = Annotated[RecommenderService, Depends(get_recommender)]


@router.get("/skills", response_model=Skills, responses=_ERRORS)
async def skills(handle: HandlePath, service: RecommenderDep) -> Skills:
    """Per-tag skill theta ± sigma and attempt counts (per-tag IRT with shrinkage, PLAN.md §5.2),
    weakest first. Refit on every sync."""
    return await service.skills(handle)


@router.get("/recommendations", response_model=Recommendations, responses=_ERRORS)
async def recommendations(
    handle: HandlePath,
    service: RecommenderDep,
    strategy: Annotated[
        Strategy,
        Query(description="`ltr` (LightGBM ranker) or `baseline` (B2 weak-tag heuristic)."),
    ] = "ltr",
) -> Recommendations:
    """Today's top 10 problems with scores and reasons, computed once per (handle, UTC day,
    strategy, model version) and stored. `ltr` falls back to `baseline` with `fallback_reason`
    `gate_failed` (no shippable ranker) or `cold_start` (< 30 submissions or no practice)."""
    return await service.recommendations(handle, strategy)
