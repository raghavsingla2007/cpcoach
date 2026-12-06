"""Append-only raw response storage: ``<out_dir>/<name>.jsonl.gz``.

Every record is one JSON line written as its own gzip member (multi-member gzip files read
back transparently with ``gzip.open``). After a write is flushed and fsynced, the caller commits
the new file size in the checkpoint. On startup ``recover()`` truncates each file to its
committed size, so a record half-written by a killed run (or written but never committed) is
dropped and the file stays readable. Records look like::

    {"method": "user.status", "key": "tourist", "params": {...}, "fetched_at": 1765000000,
     "result": <verbatim Codeforces result>}
"""

from __future__ import annotations

import gzip
import json
import logging
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .checkpoint import Checkpoint

logger = logging.getLogger(__name__)

SUFFIX = ".jsonl.gz"


class RawStoreError(RuntimeError):
    """A raw file is shorter than the checkpoint says: data was lost or moved."""


class RawStore:
    def __init__(self, directory: Path, checkpoint: Checkpoint) -> None:
        self.dir = directory
        self._cp = checkpoint

    def path(self, name: str) -> Path:
        return self.dir / f"{name}{SUFFIX}"

    def recover(self) -> dict[str, int]:
        """Truncate uncommitted tails. Returns ``{file: bytes_dropped}`` for files changed."""
        committed = self._cp.committed_files()
        dropped: dict[str, int] = {}
        for path in sorted(self.dir.glob(f"*{SUFFIX}")):
            name = path.name.removesuffix(SUFFIX)
            size = path.stat().st_size
            keep = committed.get(name, 0)
            if size < keep:
                raise RawStoreError(
                    f"{path} is {size} bytes but the checkpoint committed {keep}; "
                    "the raw data was modified outside the crawler"
                )
            if size > keep:
                with path.open("r+b") as f:
                    f.truncate(keep)
                    f.flush()
                    os.fsync(f.fileno())
                dropped[name] = size - keep
                logger.warning(
                    "dropped uncommitted raw bytes", extra={"file": path.name, "bytes": size - keep}
                )
        for name, keep in committed.items():
            if keep > 0 and not self.path(name).exists():
                raise RawStoreError(f"{self.path(name)} is missing but the checkpoint has data")
        return dropped

    def append(self, name: str, record: dict[str, Any]) -> int:
        """Append one record durably; returns the new file size (to commit in the checkpoint)."""
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        blob = gzip.compress(line.encode("utf-8"), compresslevel=6)
        path = self.path(name)
        with path.open("ab") as f:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
            return f.tell()


def iter_records(path: Path) -> Iterator[dict[str, Any]]:
    """Read every record of a raw ``*.jsonl.gz`` file."""
    if not path.exists():
        return
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record: dict[str, Any] = json.loads(line)
                yield record
