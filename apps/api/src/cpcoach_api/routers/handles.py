"""``/handles/{h}``: stored profile and on-demand sync (logic lives in services/sync.py)."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Path, Request

from ..config import Settings, get_settings
from ..db.models import CFHandle
from ..errors import APIError
from ..repositories.handles import HandleCounts
from ..schemas.handles import HandleCountsOut, HandleProfile, SyncSummary
from ..services.sync import HANDLE_PATTERN, HandleSyncService

router = APIRouter(prefix="/handles", tags=["handles"])

HandlePath = Annotated[
    str, Path(pattern=HANDLE_PATTERN, description="Codeforces handle (case-insensitive).")
]

_ERRORS: dict[int | str, dict[str, object]] = {
    404: {"description": "`not_synced` / `handle_not_found`"},
    503: {"description": "`cf_busy` / `cf_unavailable` (with `Retry-After`)"},
}


def get_sync_service(request: Request) -> HandleSyncService:
    service: HandleSyncService | None = getattr(request.app.state, "sync", None)
    if service is None:
        raise APIError(503, "db_not_configured", "The database is not configured.")
    return service


SyncServiceDep = Annotated[HandleSyncService, Depends(get_sync_service)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


def _profile(
    row: CFHandle, counts: HandleCounts, now: datetime, settings: Settings
) -> HandleProfile:
    assert row.last_synced_at is not None
    return HandleProfile(
        handle=row.handle,
        rating=row.rating,
        max_rating=row.max_rating,
        rank=row.rank,
        contest_count=row.contest_count,
        last_synced_at=row.last_synced_at,
        stale=(now - row.last_synced_at).total_seconds() > settings.handle_stale_seconds,
        counts=HandleCountsOut(**counts.__dict__),
    )


@router.get("/{handle}", response_model=HandleProfile, responses=_ERRORS)
async def get_handle(
    handle: HandlePath, service: SyncServiceDep, settings: SettingsDep
) -> HandleProfile:
    """Stored profile and `last_synced_at`. `404 not_synced` if the handle was never synced."""
    row, counts = await service.get(handle)
    return _profile(row, counts, service.now(), settings)


@router.post("/{handle}/sync", response_model=SyncSummary, responses=_ERRORS)
async def sync_handle(
    handle: HandlePath, service: SyncServiceDep, settings: SettingsDep
) -> SyncSummary:
    """Synchronous sync from Codeforces (debounced to once per 5 minutes per handle)."""
    r = await service.sync(handle)
    return SyncSummary(
        status=r.status,
        first_sync=r.first_sync,
        new_submissions=r.new_submissions,
        cf_calls=r.cf_calls,
        duration_ms=r.duration_ms,
        profile=_profile(r.handle, r.counts, service.now(), settings),
    )
