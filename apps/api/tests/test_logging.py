from __future__ import annotations

import json
import logging

import httpx
import pytest

from cpcoach_api.config import Settings
from cpcoach_api.main import create_app


async def test_json_logs_include_request_line_and_stdlib_records(
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = Settings(_env_file=None, log_format="json")  # type: ignore[call-arg]
    app = create_app(settings)

    @app.get("/api/v1/_test/stdlib-log")
    async def stdlib_log() -> dict[str, bool]:
        # Same style as cf_client: plain stdlib logging with extra= fields.
        logging.getLogger("cpcoach_cf_client.client").warning(
            "codeforces call failed; retrying", extra={"cf_method": "user.info", "attempt": 1}
        )
        return {"ok": True}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.get("/api/v1/_test/stdlib-log", headers={"X-Request-ID": "req-42"})
    assert r.status_code == 200

    lines = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.strip()]
    cf = next(e for e in lines if e["event"] == "codeforces call failed; retrying")
    assert cf["cf_method"] == "user.info" and cf["request_id"] == "req-42"
    assert cf["level"] == "warning"
    access = next(e for e in lines if e["event"] == "request")
    assert access["method"] == "GET"
    assert access["path"] == "/api/v1/_test/stdlib-log"
    assert access["status"] == 200
    assert access["request_id"] == "req-42"
    assert isinstance(access["duration_ms"], float)
