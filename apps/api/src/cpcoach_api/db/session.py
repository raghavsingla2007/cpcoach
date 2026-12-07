"""Async engine + session factory (asyncpg), and the DB ping used by ``/health``.

One engine per process, created in the app lifespan (``create_async_engine`` does not connect
until first use). The pool is small: Render free has 0.1 CPU and Neon's free tier limits
connections. ``pool_pre_ping`` + ``pool_recycle`` survive Neon suspending an idle compute.
"""

from __future__ import annotations

import asyncio

import structlog
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from .url import DatabaseURL, normalize_database_url

SessionFactory = async_sessionmaker[AsyncSession]

logger = structlog.stdlib.get_logger(__name__)


def create_engine(raw_url: str, *, pool_size: int = 5, max_overflow: int = 5) -> AsyncEngine:
    db: DatabaseURL = normalize_database_url(raw_url)
    return create_async_engine(
        db.url,
        connect_args=db.connect_args,
        pool_size=pool_size,
        max_overflow=max_overflow,
        pool_pre_ping=True,
        pool_recycle=300,
        pool_timeout=10,
    )


def create_session_factory(engine: AsyncEngine) -> SessionFactory:
    return async_sessionmaker(engine, expire_on_commit=False)


PING_TIMEOUT_S = 5.0  # a waking Neon compute takes a few seconds


async def ping(engine: AsyncEngine, *, limit_s: float = PING_TIMEOUT_S) -> bool:
    """``SELECT 1``, giving up after ``limit_s`` seconds."""
    try:
        async with asyncio.timeout(limit_s), engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
    except Exception as exc:  # any failure means "not reachable"
        # Type only: driver messages can include host names, and the URL is a secret.
        logger.warning("database ping failed", error=type(exc).__name__)
        return False
    return True
