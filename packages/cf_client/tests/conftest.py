from __future__ import annotations

import asyncio
import json
from functools import cache
from pathlib import Path
from typing import Any

import httpx
import pytest


class FakeClock:
    """Deterministic monotonic clock whose ``sleep`` advances time instantly."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        # Yield first so concurrent callers can all book their slots (as with a real sleep).
        # Time then advances by each requested amount; with concurrent sleepers this
        # over-advances the shared clock, so concurrency tests assert on ``sleeps`` only.
        self.sleeps.append(seconds)
        await asyncio.sleep(0)
        self.now += seconds


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


# ----------------------------------------------------------------- recorded CF fixtures
FIXTURES_DIR = Path(__file__).parent / "fixtures" / "cf"


@cache
def _manifest() -> dict[str, Any]:
    data: dict[str, Any] = json.loads((FIXTURES_DIR / "manifest.json").read_text("utf-8"))
    return data


def fixture_meta(name: str) -> dict[str, Any]:
    """Manifest entry for a recorded fixture (method, params, http_status, trim notes)."""
    meta: dict[str, Any] = _manifest()["files"][name]
    return meta


def fixture_body(name: str) -> Any:
    return json.loads((FIXTURES_DIR / name).read_text("utf-8"))


def fixture_response(name: str) -> httpx.Response:
    """Replay a recorded fixture with the HTTP status Codeforces originally returned."""
    return httpx.Response(fixture_meta(name)["http_status"], json=fixture_body(name))
