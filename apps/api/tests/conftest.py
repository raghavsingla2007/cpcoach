"""API test fixtures. ``apps/api/tests`` is not a package (avoids a pytest importlib-mode
clash with ``packages/*/tests``), so helpers are provided as fixtures.

Database tests use a dedicated database (``TEST_DATABASE_URL``, default ``cpcoach_test`` on the
docker-compose Postgres). It is created if missing and migrated to head once per session;
tables are truncated after every test. Without a reachable Postgres the DB tests are skipped
locally (``make db-up`` to run them) but **fail** in CI.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from typing import Any

import asyncpg
import httpx
import pytest
import respx
from alembic import command
from alembic.config import Config
from fastapi import FastAPI
from pydantic import SecretStr
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from cpcoach_api.config import Settings
from cpcoach_api.db.models import Base
from cpcoach_api.db.session import SessionFactory, create_engine, create_session_factory
from cpcoach_api.db.url import normalize_database_url
from cpcoach_api.main import create_app
from cpcoach_api.services.codeforces import CodeforcesGateway
from cpcoach_cf_client import AsyncRateLimiter, CodeforcesClient

API_DIR = Path(__file__).resolve().parents[1]
DEFAULT_TEST_DB = "postgresql+asyncpg://cpcoach:cpcoach@localhost:5432/cpcoach_test"


@pytest.fixture
def settings() -> Settings:
    # _env_file=None: tests never read a developer's local .env.
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        git_sha="abc1234",
        cors_origins="http://localhost:3000,https://cpcoach.example.app",  # type: ignore[arg-type]
        catalog_sync_on_startup=False,  # tests opt in explicitly (and mock Codeforces)
    )


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    return create_app(settings)


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    # Run the app lifespan (engine setup/teardown) like uvicorn does.
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac


# ----------------------------------------------------------------------------- codeforces
CF_BASE = "https://codeforces.com/api"  # the default base URL; respx intercepts it
FIXTURES_DIR = Path(__file__).parent / "fixtures" / "cf"


def load_cf_fixture(name: str) -> Any:
    """Recorded Codeforces response body (``{"status": ..., "result": ...}``)."""
    return json.loads((FIXTURES_DIR / name).read_text("utf-8"))


@pytest.fixture
def cf_fixture() -> Callable[[str], Any]:
    return load_cf_fixture


async def _no_sleep(_: float) -> None:
    await asyncio.sleep(0)


def make_fast_gateway() -> CodeforcesGateway:
    """Real client + limiter + retries, but sleeps are instant (respx mocks the HTTP layer)."""
    limiter = AsyncRateLimiter(2.1, max_wait=30, sleep=_no_sleep)
    return CodeforcesGateway(
        CodeforcesClient(base_url=CF_BASE, limiter=limiter, sleep=_no_sleep, max_attempts=2)
    )


@pytest.fixture
def fast_gateway_factory() -> Callable[[], CodeforcesGateway]:
    return make_fast_gateway


@pytest.fixture
async def fast_cf() -> AsyncIterator[CodeforcesGateway]:
    gateway = make_fast_gateway()
    try:
        yield gateway
    finally:
        await gateway.aclose()


@pytest.fixture
def cf_mock() -> Iterator[respx.MockRouter]:
    """respx router for Codeforces; any unmocked request fails the test (never the network)."""
    with respx.mock(base_url=CF_BASE, assert_all_called=False) as router:
        yield router


# ----------------------------------------------------------------------------- database
def alembic_config(database_url: str) -> Config:
    cfg = Config(str(API_DIR / "alembic.ini"))
    cfg.attributes["database_url"] = database_url
    cfg.attributes["skip_logging_config"] = True  # keep pytest's logging setup
    return cfg


async def _ensure_database(url: str) -> None:
    db = normalize_database_url(url)
    name = db.url.database
    assert name and name.endswith("_test"), "refusing to use a non-test database for tests"
    admin = db.url.set(drivername="postgresql", database="postgres")
    conn = await asyncpg.connect(
        admin.render_as_string(hide_password=False), timeout=5, **db.connect_args
    )
    try:
        exists = await conn.fetchval("SELECT 1 FROM pg_database WHERE datname = $1", name)
        if not exists:
            await conn.execute(f'CREATE DATABASE "{name}"')
    finally:
        await conn.close()


@pytest.fixture(scope="session")
def database_url() -> Iterator[str]:
    """A migrated, empty test database (schema rebuilt from scratch once per session)."""
    url = os.environ.get("TEST_DATABASE_URL", DEFAULT_TEST_DB)
    try:
        asyncio.run(_ensure_database(url))
    except (OSError, asyncpg.PostgresError, TimeoutError) as exc:
        msg = f"test Postgres unreachable ({type(exc).__name__}); run `make db-up`"
        if os.environ.get("CI"):
            pytest.fail(msg)
        pytest.skip(msg)
    cfg = alembic_config(url)
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")
    yield url


TABLES = ", ".join(t.name for t in reversed(Base.metadata.sorted_tables))


@pytest.fixture
async def db_engine(database_url: str) -> AsyncIterator[AsyncEngine]:
    engine = create_engine(database_url, pool_size=2, max_overflow=2)
    try:
        yield engine
    finally:
        async with engine.begin() as conn:
            await conn.execute(text(f"TRUNCATE {TABLES} RESTART IDENTITY CASCADE"))
        await engine.dispose()


@pytest.fixture
def db_sessions(db_engine: AsyncEngine) -> SessionFactory:
    return create_session_factory(db_engine)


@pytest.fixture
async def db_session(db_sessions: SessionFactory) -> AsyncIterator[AsyncSession]:
    async with db_sessions() as session:
        yield session


@pytest.fixture
def db_settings(settings: Settings, database_url: str) -> Settings:
    return settings.model_copy(update={"database_url": SecretStr(database_url)})


@pytest.fixture
async def db_client(
    db_settings: Settings, db_engine: AsyncEngine
) -> AsyncIterator[httpx.AsyncClient]:
    """Client for an app wired to the test database (db_engine truncates after the test)."""
    app = create_app(db_settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac
