"""Render free has 512 MB RAM: the API process must not import heavy data libraries."""

from __future__ import annotations

import json
import subprocess
import sys

FORBIDDEN = ("pandas", "polars", "pyarrow", "duckdb")


def test_api_does_not_import_heavy_data_libraries() -> None:
    # Fresh interpreter, so modules imported by other tests (or pytest plugins) don't count.
    code = (
        "import json, sys\n"
        "from cpcoach_api.main import create_app\n"
        "create_app()\n"
        f"print(json.dumps(sorted(m for m in {FORBIDDEN!r} if m in sys.modules)))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": "", "LOG_FORMAT": "json"},
        cwd="/",  # no local .env
    )
    assert json.loads(out.stdout.strip().splitlines()[-1]) == []
