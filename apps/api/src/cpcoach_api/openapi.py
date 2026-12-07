"""Dump the API's OpenAPI document without running a server (``make gen-api``, CI drift check).

    uv run python -m cpcoach_api.openapi [OUTPUT]    # default: stdout

``create_app()`` does not connect to anything (the DB engine and Codeforces client are created
in the lifespan, which is not run here), and settings come from defaults only (no ``.env``), so
the output is the same on every machine. Keys are sorted for stable diffs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from .config import Settings
from .main import create_app


def openapi_document() -> dict[str, Any]:
    settings = Settings(_env_file=None, catalog_sync_on_startup=False)
    return create_app(settings).openapi()


def render() -> str:
    return json.dumps(openapi_document(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    text = render()
    if args:
        Path(args[0]).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
