"""``python -m cpcoach_api.openapi``: deterministic, server-free, and in sync with apps/web."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from cpcoach_api.openapi import main, render

COMMITTED = Path(__file__).resolve().parents[3] / "apps/web/src/lib/api/openapi.json"


def test_render_is_deterministic_and_complete() -> None:
    text = render()
    assert text == render()
    doc = json.loads(text)
    assert doc["info"]["title"] == "CPCoach API"
    for path in (
        "/api/v1/health",
        "/api/v1/handles/{handle}",
        "/api/v1/handles/{handle}/sync",
        "/api/v1/handles/{handle}/analytics/overview",
        "/api/v1/handles/{handle}/analytics/tags",
        "/api/v1/handles/{handle}/analytics/rating-history",
        "/api/v1/handles/{handle}/analytics/upsolve",
    ):
        assert path in doc["paths"]


def test_writes_to_a_file(tmp_path: Path) -> None:
    out = tmp_path / "openapi.json"
    main([str(out)])
    assert out.read_text("utf-8") == render()


def test_runs_without_env_or_database() -> None:
    out = subprocess.run(
        [sys.executable, "-m", "cpcoach_api.openapi"],
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": ""},
        cwd="/",  # no local .env
    )
    assert json.loads(out.stdout)["openapi"].startswith("3.")


def test_committed_web_copy_is_current() -> None:
    """The web app's generated types come from this file: run `make gen-api` if this fails."""
    assert COMMITTED.read_text("utf-8") == render(), "OpenAPI drift: run `make gen-api`"
