"""Render free has 512 MB RAM: the API process must not import heavy data libraries.

``packages/core`` is imported by the API, so every core module is held to a stricter rule:
numpy is its only third-party dependency (no scipy/scikit-learn either).
"""

from __future__ import annotations

import json
import subprocess
import sys

FORBIDDEN = ("pandas", "polars", "pyarrow", "duckdb")
FORBIDDEN_IN_CORE = (*FORBIDDEN, "scipy", "sklearn", "lightgbm", "matplotlib")


def _imported_after(setup: str, modules: tuple[str, ...]) -> list[str]:
    # Fresh interpreter, so modules imported by other tests (or pytest plugins) don't count.
    code = (
        "import json, sys\n"
        f"{setup}\n"
        f"print(json.dumps(sorted(m for m in {modules!r} if m in sys.modules)))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": "", "LOG_FORMAT": "json"},
        cwd="/",  # no local .env
    )
    result: list[str] = json.loads(out.stdout.strip().splitlines()[-1])
    return result


def test_api_does_not_import_heavy_data_libraries() -> None:
    setup = "from cpcoach_api.main import create_app\ncreate_app()"
    assert _imported_after(setup, FORBIDDEN) == []


def test_core_imports_only_numpy() -> None:
    setup = (
        "import importlib, pkgutil, cpcoach_core\n"
        "mods = [m.name for m in pkgutil.iter_modules(cpcoach_core.__path__)]\n"
        "assert mods, 'no core modules found'\n"
        "for m in mods:\n"
        "    importlib.import_module(f'cpcoach_core.{m}')"
    )
    assert _imported_after(setup, FORBIDDEN_IN_CORE) == []
