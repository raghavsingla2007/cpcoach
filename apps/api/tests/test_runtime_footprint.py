"""Render free has 512 MB RAM: the API process must not import heavy data libraries.

* The API's **locked dependency closure** (``uv.lock``, what the image installs) must not
  contain pandas, polars, pyarrow, duckdb or scikit-learn. lightgbm (+ numpy, scipy, narwhals)
  is allowed (PLAN.md §5.7).
* The app and the model bundle must load and predict **without** those libraries. The dev
  virtualenv has them (``ml/`` needs them) and lightgbm imports scikit-learn opportunistically
  when it is installed, so the subprocess blocks their import, as in the image.
* ``packages/core`` is imported by the API, so every core module is held to a stricter rule:
  numpy is its only third-party dependency (no scipy/scikit-learn/lightgbm either).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

FORBIDDEN = ("pandas", "polars", "pyarrow", "duckdb", "sklearn")
FORBIDDEN_DISTRIBUTIONS = {"pandas", "polars", "pyarrow", "duckdb", "scikit-learn"}
FORBIDDEN_IN_CORE = (*FORBIDDEN, "scipy", "lightgbm", "matplotlib")
REPO = Path(__file__).resolve().parents[3]
# Installed into sys.meta_path first: importing a forbidden package fails like in the image.
BLOCKER = (
    "import importlib.abc, sys\n"
    "class _Block(importlib.abc.MetaPathFinder):\n"
    f"    names = {FORBIDDEN!r}\n"
    "    def find_spec(self, name, path=None, target=None):\n"
    "        if name.split('.')[0] in self.names:\n"
    "            raise ModuleNotFoundError(f'No module named {name!r} (blocked)', name=name)\n"
    "        return None\n"
    "sys.meta_path.insert(0, _Block())\n"
)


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
    assert _imported_after(BLOCKER + setup, FORBIDDEN) == []


def test_model_loads_and_predicts_without_heavy_libraries() -> None:
    setup = (
        "import numpy as np\n"
        "from cpcoach_api.config import DEFAULT_MODEL_DIR\n"
        "from cpcoach_api.ml_runtime.model import load_model\n"
        "from cpcoach_core.features import FEATURE_NAMES\n"
        "m = load_model(DEFAULT_MODEL_DIR)\n"
        "assert m.use_ranker\n"
        "assert m.predict(np.zeros((4, len(FEATURE_NAMES)), np.float32)).shape == (4,)"
    )
    assert _imported_after(BLOCKER + setup, FORBIDDEN) == []


def _closure(lock: dict[str, Any], root: str) -> set[str]:
    """Names of every package ``root`` depends on (transitively, extras included)."""
    packages = {p["name"]: p for p in lock["package"]}
    visited: set[tuple[str, tuple[str, ...]]] = set()
    names: set[str] = set()
    todo: list[tuple[str, tuple[str, ...]]] = [(root, ())]
    while todo:
        key = todo.pop()
        if key in visited:
            continue
        visited.add(key)
        name, extras = key
        pkg = packages[name]
        deps = list(pkg.get("dependencies", []))
        for extra in extras:
            deps += pkg.get("optional-dependencies", {}).get(extra, [])
        for d in deps:
            names.add(d["name"])
            todo.append((d["name"], tuple(d.get("extra", []))))
    return names


def test_api_dependency_closure_excludes_heavy_libraries() -> None:
    lock = tomllib.loads((REPO / "uv.lock").read_text("utf-8"))
    closure = _closure(lock, "cpcoach-api")
    assert {"lightgbm", "numpy", "fastapi", "cpcoach-core"} <= closure
    assert closure & FORBIDDEN_DISTRIBUTIONS == set()
    # Positive control: the walker does find them where they belong (the ML pipeline).
    assert {"polars", "scikit-learn", "duckdb"} <= _closure(lock, "cpcoach-ml")


def test_core_imports_only_numpy() -> None:
    setup = (
        "import importlib, pkgutil, cpcoach_core\n"
        "mods = [m.name for m in pkgutil.iter_modules(cpcoach_core.__path__)]\n"
        "assert mods, 'no core modules found'\n"
        "for m in mods:\n"
        "    importlib.import_module(f'cpcoach_core.{m}')"
    )
    assert _imported_after(setup, FORBIDDEN_IN_CORE) == []
