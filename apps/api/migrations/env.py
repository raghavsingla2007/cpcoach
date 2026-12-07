"""Alembic environment (async, asyncpg).

URL resolution, first match wins:
1. ``config.attributes["database_url"]`` (tests pass the test database this way);
2. ``DATABASE_URL`` from the environment or ``.env``, via the app's Settings.

The raw URL is normalised exactly like the app's (``cpcoach_api.db.url``): asyncpg scheme,
libpq-only params removed, SSL required for remote hosts. The URL is never printed.
"""

from __future__ import annotations

import asyncio
from logging.config import fileConfig

from alembic import context
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from cpcoach_api.config import Settings
from cpcoach_api.db.models import Base
from cpcoach_api.db.url import normalize_database_url

config = context.config
if config.config_file_name is not None and not config.attributes.get("skip_logging_config"):
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata


def _raw_url() -> str:
    url = config.attributes.get("database_url")
    if url:
        return str(url)
    settings = Settings()
    if settings.database_url is None:
        raise SystemExit("DATABASE_URL is not set (env var or .env)")
    return settings.database_url.get_secret_value()


def _configure(connection: Connection | None = None, **kwargs: object) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
        compare_server_default=True,
        transaction_per_migration=True,
        **kwargs,  # type: ignore[arg-type]
    )


def run_migrations_offline() -> None:
    """``alembic upgrade head --sql``: emit SQL without connecting."""
    db = normalize_database_url(_raw_url())
    _configure(url=db.url, literal_binds=True, dialect_opts={"paramstyle": "named"})
    with context.begin_transaction():
        context.run_migrations()


def _run_sync(connection: Connection) -> None:
    _configure(connection)
    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    db = normalize_database_url(_raw_url())
    engine = create_async_engine(db.url, connect_args=db.connect_args, poolclass=NullPool)
    try:
        async with engine.connect() as connection:
            await connection.run_sync(_run_sync)
    finally:
        await engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
