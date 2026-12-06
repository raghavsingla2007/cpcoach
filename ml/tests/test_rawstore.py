from __future__ import annotations

from pathlib import Path

import pytest

from cpcoach_ml.crawl.checkpoint import Checkpoint
from cpcoach_ml.crawl.rawstore import RawStore, RawStoreError, iter_records


def test_recover_truncates_uncommitted_tail(tmp_path: Path) -> None:
    cp = Checkpoint(tmp_path / "cp.sqlite")
    store = RawStore(tmp_path, cp)
    size = store.append("user_status", {"key": "a", "result": [1]})
    cp.record_ok("user_status", "a", n_records=1, file="user_status", size=size)
    # A record written but never committed, then a half-written gzip member (killed run).
    store.append("user_status", {"key": "b", "result": [2]})
    with store.path("user_status").open("ab") as f:
        f.write(b"\x1f\x8b\x08partial")

    dropped = store.recover()

    assert dropped["user_status"] > 0
    assert [r["key"] for r in iter_records(store.path("user_status"))] == ["a"]
    cp.close()


def test_recover_drops_files_never_committed(tmp_path: Path) -> None:
    cp = Checkpoint(tmp_path / "cp.sqlite")
    store = RawStore(tmp_path, cp)
    store.append("rated_list", {"result": []})
    store.recover()
    assert list(iter_records(store.path("rated_list"))) == []
    cp.close()


def test_recover_refuses_when_file_shorter_than_committed(tmp_path: Path) -> None:
    cp = Checkpoint(tmp_path / "cp.sqlite")
    store = RawStore(tmp_path, cp)
    size = store.append("user_status", {"key": "a"})
    cp.record_ok("user_status", "a", n_records=0, file="user_status", size=size + 10)
    with pytest.raises(RawStoreError):
        store.recover()
    cp.close()
