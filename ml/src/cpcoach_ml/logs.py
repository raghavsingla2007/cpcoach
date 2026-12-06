"""Key-value logging for the ML CLI (stdlib ``logging``; no ``print``).

Lines look like ``2026-12-06T21:03:10Z INFO progress stage=user_status done=120/3000 ...``.
Fields passed via ``extra=`` are appended as ``key=value`` pairs.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

_STD_ATTRS = frozenset(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {
    "message",
    "asctime",
    "taskName",
}


class KeyValueFormatter(logging.Formatter):
    def __init__(self) -> None:
        super().__init__(fmt="%(asctime)s %(levelname)s %(message)s", datefmt="%Y-%m-%dT%H:%M:%SZ")
        self.converter = time.gmtime  # timestamps in UTC (the trailing Z)

    def format(self, record: logging.LogRecord) -> str:
        base = super().format(record)
        extras = [f"{k}={_fmt(v)}" for k, v in record.__dict__.items() if k not in _STD_ATTRS]
        return f"{base} {' '.join(extras)}" if extras else base


def _fmt(value: object) -> str:
    text = str(value)
    return f'"{text}"' if (" " in text or not text) else text


def configure_logging(level: str = "INFO", log_file: Path | None = None) -> None:
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(level.upper())
    formatter = KeyValueFormatter()
    stream = logging.StreamHandler(sys.stderr)
    stream.setFormatter(formatter)
    root.addHandler(stream)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)
    # httpx logs every request at INFO; keep the crawl log readable.
    logging.getLogger("httpx").setLevel(logging.WARNING)
