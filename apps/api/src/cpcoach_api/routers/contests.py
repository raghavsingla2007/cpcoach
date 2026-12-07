"""``/contests/upcoming`` and ``/handles/{h}/whatif`` (PLAN.md §5.8, §6). Thin: the logic is in
services/contests.py."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request

from ..deps import HandlePath
from ..errors import APIError
from ..schemas.contests import UpcomingContests, WhatIf
from ..services.contests import ContestService

router = APIRouter(tags=["contests"])


def get_contest_service(request: Request) -> ContestService:
    service: ContestService | None = getattr(request.app.state, "contests", None)
    if service is None:
        raise APIError(503, "db_not_configured", "The database is not configured.")
    return service


ContestServiceDep = Annotated[ContestService, Depends(get_contest_service)]


@router.get("/contests/upcoming", response_model=UpcomingContests)
async def upcoming(service: ContestServiceDep) -> UpcomingContests:
    """Contests that have not started yet, soonest first (from the stored catalog)."""
    return await service.upcoming()


@router.get(
    "/handles/{handle}/whatif",
    response_model=WhatIf,
    responses={
        404: {"description": "`not_synced` / `contest_not_found` / `no_reference_contest`"},
        422: {"description": "`division_unknown`: not a Div. 1/2/3/4 round"},
        503: {"description": "`cf_busy` / `cf_unavailable` (with `Retry-After`)"},
    },
)
async def whatif(
    handle: HandlePath,
    service: ContestServiceDep,
    contest_id: Annotated[int, Query(gt=0, description="The (upcoming) contest.")],
) -> WhatIf:
    """**Estimated** rating change at ranks 1 ... 10000 and the break-even rank, computed with
    the Codeforces rating formula on the participant pool of the most recent rated round of
    the same division (`reference_contest_*`, `pool_size`). Label it as an estimate."""
    return await service.what_if(handle, contest_id)
