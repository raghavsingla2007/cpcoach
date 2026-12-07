from __future__ import annotations

import re
from typing import Annotated

import httpx
import pytest
from fastapi import FastAPI, Query

from cpcoach_api import __version__
from cpcoach_api.config import Settings
from cpcoach_api.errors import APIError

ALLOWED = "http://localhost:3000"


@pytest.fixture
def extra_routes(app: FastAPI) -> FastAPI:
    """Test-only routes for exercising the error paths."""

    @app.get("/api/v1/_test/items")
    async def items(limit: Annotated[int, Query(ge=1, le=50)]) -> dict[str, int]:
        return {"limit": limit}

    @app.get("/api/v1/_test/boom")
    async def boom() -> None:
        raise RuntimeError("secret internal detail")

    @app.get("/api/v1/_test/not-synced")
    async def not_synced() -> None:
        raise APIError(404, "not_synced", "Handle has never been synced.")

    return app


async def test_health(client: httpx.AsyncClient) -> None:
    r = await client.get("/api/v1/health")
    assert r.status_code == 200
    body = r.json()
    version = body.pop("model_version")
    assert re.fullmatch(r"\d{8}T\d{6}Z\.[0-9a-f]{8}", version)
    assert body == {
        "status": "ok",
        "version": __version__,
        "git_sha": "abc1234",
        "db": "not_configured",
        "cf_last_ok_at": None,
        "gate_passed": True,
    }


def test_git_sha_defaults_to_dev() -> None:
    assert Settings(_env_file=None).git_sha == "dev"  # type: ignore[call-arg]


async def test_request_id_is_generated(client: httpx.AsyncClient) -> None:
    a = await client.get("/api/v1/health")
    b = await client.get("/api/v1/health")
    assert re.fullmatch(r"[0-9a-f]{32}", a.headers["x-request-id"])
    assert a.headers["x-request-id"] != b.headers["x-request-id"]


async def test_request_id_is_echoed(client: httpx.AsyncClient) -> None:
    r = await client.get("/api/v1/health", headers={"X-Request-ID": "abc-123.x_y"})
    assert r.headers["x-request-id"] == "abc-123.x_y"


async def test_unsafe_request_id_is_replaced(client: httpx.AsyncClient) -> None:
    r = await client.get("/api/v1/health", headers={"X-Request-ID": "bad id\twith spaces"})
    assert re.fullmatch(r"[0-9a-f]{32}", r.headers["x-request-id"])


async def test_404_envelope(client: httpx.AsyncClient) -> None:
    r = await client.get("/api/v1/nope")
    assert r.status_code == 404
    assert r.json() == {"error": {"code": "not_found", "message": "Not Found"}}
    assert "x-request-id" in r.headers


async def test_405_envelope(client: httpx.AsyncClient) -> None:
    r = await client.delete("/api/v1/health")
    assert r.status_code == 405
    assert r.json()["error"]["code"] == "method_not_allowed"


@pytest.mark.usefixtures("extra_routes")
async def test_validation_error_envelope(client: httpx.AsyncClient) -> None:
    r = await client.get("/api/v1/_test/items", params={"limit": "lots"})
    assert r.status_code == 422
    body = r.json()
    assert body["error"]["code"] == "validation_error"
    assert body["error"]["message"].startswith("query.limit:")
    assert "lots" not in body["error"]["message"]  # input is not echoed


@pytest.mark.usefixtures("extra_routes")
async def test_api_error_carries_custom_code(client: httpx.AsyncClient) -> None:
    r = await client.get("/api/v1/_test/not-synced")
    assert r.status_code == 404
    assert r.json() == {"error": {"code": "not_synced", "message": "Handle has never been synced."}}


@pytest.mark.usefixtures("extra_routes")
async def test_unhandled_exception_envelope_without_details(client: httpx.AsyncClient) -> None:
    r = await client.get("/api/v1/_test/boom", headers={"Origin": ALLOWED})
    assert r.status_code == 500
    assert r.json() == {"error": {"code": "internal_error", "message": "Internal server error."}}
    assert "secret" not in r.text and "Traceback" not in r.text
    assert "x-request-id" in r.headers
    assert r.headers["access-control-allow-origin"] == ALLOWED  # browser can read the error


async def test_cors_allowed_origin(client: httpx.AsyncClient) -> None:
    r = await client.get("/api/v1/health", headers={"Origin": ALLOWED})
    assert r.headers["access-control-allow-origin"] == ALLOWED
    assert "x-request-id" in r.headers["access-control-expose-headers"].lower()


async def test_cors_preflight_allowed_origin(client: httpx.AsyncClient) -> None:
    r = await client.options(
        "/api/v1/health",
        headers={"Origin": ALLOWED, "Access-Control-Request-Method": "GET"},
    )
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == ALLOWED
    assert "x-request-id" in r.headers


async def test_cors_disallowed_origin(client: httpx.AsyncClient) -> None:
    evil = "https://evil.example.com"
    r = await client.get("/api/v1/health", headers={"Origin": evil})
    assert "access-control-allow-origin" not in r.headers
    pre = await client.options(
        "/api/v1/health", headers={"Origin": evil, "Access-Control-Request-Method": "GET"}
    )
    assert pre.status_code == 400
    assert "access-control-allow-origin" not in pre.headers


def test_cors_origins_parsing_and_no_wildcard() -> None:
    s = Settings(_env_file=None, cors_origins=" http://localhost:3000/ , https://b.test ")  # type: ignore[call-arg, arg-type]
    assert s.cors_origins == ["http://localhost:3000", "https://b.test"]
    with pytest.raises(ValueError, match="wildcard"):
        Settings(_env_file=None, cors_origins="*")  # type: ignore[call-arg, arg-type]


@pytest.mark.parametrize(
    ("origin", "error"),
    [
        ("http://cpcoach.vercel.app", "https"),  # plain http only for localhost
        ("https://cpcoach.vercel.app/path", "scheme://host"),
        ("cpcoach.vercel.app", "scheme://host"),
        ("ftp://x.test", "scheme://host"),
    ],
)
def test_cors_origins_must_be_exact_https_origins(origin: str, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        Settings(_env_file=None, cors_origins=origin)  # type: ignore[call-arg, arg-type]


async def test_cors_exposes_retry_after(client: httpx.AsyncClient) -> None:
    r = await client.get("/api/v1/health", headers={"Origin": ALLOWED})
    exposed = {h.strip().lower() for h in r.headers["access-control-expose-headers"].split(",")}
    assert {"x-request-id", "retry-after"} <= exposed


async def test_cors_preflight_rejects_unlisted_method(client: httpx.AsyncClient) -> None:
    r = await client.options(
        "/api/v1/health", headers={"Origin": ALLOWED, "Access-Control-Request-Method": "DELETE"}
    )
    assert r.status_code == 400


def test_settings_read_env_names(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CORS_ORIGINS", "https://x.test,https://y.test")
    monkeypatch.setenv("GIT_SHA", "deadbee")
    monkeypatch.setenv("LOG_LEVEL", "debug")
    monkeypatch.setenv("CF_MIN_INTERVAL_SECONDS", "2.5")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.cors_origins == ["https://x.test", "https://y.test"]
    assert (s.git_sha, s.log_level, s.cf_min_interval_seconds) == ("deadbee", "DEBUG", 2.5)


def test_git_sha_falls_back_to_render_git_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GIT_SHA", raising=False)
    monkeypatch.setenv("RENDER_GIT_COMMIT", "0123456789abcdef")
    assert Settings(_env_file=None).git_sha == "0123456789abcdef"  # type: ignore[call-arg]


def test_explicit_git_sha_wins_over_render(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_SHA", "explicit")
    monkeypatch.setenv("RENDER_GIT_COMMIT", "0123456789abcdef")
    assert Settings(_env_file=None).git_sha == "explicit"  # type: ignore[call-arg]


def test_port_from_render_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PORT", "10000")
    assert Settings(_env_file=None).port == 10000  # type: ignore[call-arg]
