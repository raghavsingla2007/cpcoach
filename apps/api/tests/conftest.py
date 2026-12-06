"""API test fixtures. ``apps/api/tests`` is not a package (avoids a pytest importlib-mode
clash with ``packages/*/tests``), so helpers are provided as fixtures."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest
from fastapi import FastAPI

from cpcoach_api.config import Settings
from cpcoach_api.main import create_app


@pytest.fixture
def settings() -> Settings:
    # _env_file=None: tests never read a developer's local .env.
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        git_sha="abc1234",
        cors_origins="http://localhost:3000,https://cpcoach.example.app",  # type: ignore[arg-type]
    )


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    return create_app(settings)


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
