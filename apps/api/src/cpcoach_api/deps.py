"""FastAPI dependencies shared by routers (DB engine/sessions live on ``app.state``)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Path, Request
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from .db.session import SessionFactory
from .errors import APIError
from .services.codeforces import CodeforcesGateway
from .services.sync import HANDLE_PATTERN


def get_engine(request: Request) -> AsyncEngine | None:
    engine: AsyncEngine | None = getattr(request.app.state, "db_engine", None)
    return engine


def get_cf(request: Request) -> CodeforcesGateway:
    cf: CodeforcesGateway = request.app.state.cf
    return cf


def get_session_factory(request: Request) -> SessionFactory:
    factory: SessionFactory | None = getattr(request.app.state, "db_sessions", None)
    if factory is None:
        raise APIError(503, "db_not_configured", "The database is not configured.")
    return factory


async def get_session(
    factory: Annotated[SessionFactory, Depends(get_session_factory)],
) -> AsyncIterator[AsyncSession]:
    async with factory() as session:
        yield session


CFDep = Annotated[CodeforcesGateway, Depends(get_cf)]
EngineDep = Annotated[AsyncEngine | None, Depends(get_engine)]
SessionFactoryDep = Annotated[SessionFactory, Depends(get_session_factory)]
SessionDep = Annotated[AsyncSession, Depends(get_session)]

# PLAN.md §6: every ``/handles/{handle}`` route validates the handle with this pattern.
HandlePath = Annotated[
    str, Path(pattern=HANDLE_PATTERN, description="Codeforces handle (case-insensitive).")
]
