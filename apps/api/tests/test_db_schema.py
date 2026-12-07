"""Initial migration vs the ORM models, and schema behaviour (local/CI Postgres)."""

from __future__ import annotations

from datetime import UTC, datetime

import httpx
import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import Connection, inspect, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from cpcoach_api.config import Settings
from cpcoach_api.db.models import Attempt, Base, CFHandle, Problem, ProblemTag
from cpcoach_api.main import create_app

EXPECTED_TABLES = {
    "contests",
    "problems",
    "problem_tags",
    "cf_handles",
    "submissions",
    "attempts",
    "rating_changes",
    "skill_estimates",
    "recommendation_lists",
    "recommendation_items",
    "contest_pools",
}
NOW = datetime(2026, 12, 7, tzinfo=UTC)


async def test_migration_creates_every_table(db_engine: AsyncEngine) -> None:
    async with db_engine.connect() as conn:
        tables = await conn.run_sync(lambda c: set(inspect(c).get_table_names()))
        ext = await conn.scalar(text("SELECT 1 FROM pg_extension WHERE extname = 'citext'"))
        version = await conn.scalar(text("SELECT version_num FROM alembic_version"))
    assert tables - {"alembic_version"} == EXPECTED_TABLES
    assert ext == 1
    assert version == "0001"


async def test_models_match_migrations(db_engine: AsyncEngine) -> None:
    """Autogenerate finds nothing to do: the models and the migration chain agree."""

    def diff(conn: Connection) -> list[object]:
        ctx = MigrationContext.configure(
            conn, opts={"compare_type": True, "compare_server_default": True}
        )
        return list(compare_metadata(ctx, Base.metadata))

    async with db_engine.connect() as conn:
        assert await conn.run_sync(diff) == []


async def test_handles_are_case_insensitive_unique(db_session: AsyncSession) -> None:
    db_session.add(CFHandle(handle="Tourist"))
    await db_session.commit()
    found = await db_session.scalar(select(CFHandle).where(CFHandle.handle == "tOURIST"))
    assert found is not None and found.handle == "Tourist"  # original case is kept
    db_session.add(CFHandle(handle="TOURIST"))
    with pytest.raises(IntegrityError):
        await db_session.commit()


async def test_attempt_context_is_checked(db_session: AsyncSession) -> None:
    h = CFHandle(handle="alice")
    p = Problem(contest_id=1, index="A", name="A", tags=[ProblemTag(tag="dp")])
    db_session.add_all([h, p])
    await db_session.flush()
    db_session.add(Attempt(handle_id=h.id, problem_id=p.id, context="contest", first_submit_at=NOW))
    await db_session.commit()
    db_session.add(
        Attempt(handle_id=h.id, problem_id=p.id, context="homework", first_submit_at=NOW)
    )
    with pytest.raises(IntegrityError, match="ck_attempts_context"):
        await db_session.commit()


async def test_deleting_a_handle_cascades(db_session: AsyncSession) -> None:
    h = CFHandle(handle="bob")
    p = Problem(contest_id=1, index="A", name="A")
    db_session.add_all([h, p])
    await db_session.flush()
    db_session.add(
        Attempt(handle_id=h.id, problem_id=p.id, context="practice", first_submit_at=NOW)
    )
    await db_session.commit()
    await db_session.delete(h)
    await db_session.commit()
    assert await db_session.scalar(select(Attempt)) is None


async def test_health_reports_db_ok(db_client: httpx.AsyncClient) -> None:
    r = await db_client.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json()["db"] == "ok"


async def test_health_reports_unreachable_db_without_failing(settings: Settings) -> None:
    from pydantic import SecretStr

    # Nothing listens on port 1: the ping fails fast and /health still answers 200.
    s = settings.model_copy(update={"database_url": SecretStr("postgresql://u:p@127.0.0.1:1/none")})
    app = create_app(s)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r = await client.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["db"] == "unavailable"
