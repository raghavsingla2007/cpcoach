"""Time-based splits relative to the crawl date C (PLAN.md §5.5)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from itertools import pairwise

import pytest

from cpcoach_ml.splits import DAY, make_splits, minus_months


def ts(*args: int) -> int:
    return int(datetime(*args, tzinfo=UTC).timestamp())  # type: ignore[misc]


def test_splits_for_the_real_crawl_date() -> None:
    c = ts(2026, 12, 6, 17, 40, 18)
    s = make_splits(c)
    assert s.test.end == c - 14 * DAY
    assert s.test.start == ts(2026, 9, 6, 17, 40, 18) - 14 * DAY
    assert s.validation.end == s.test.start - 14 * DAY
    assert s.validation.start == ts(2026, 6, 9, 17, 40, 18)
    assert s.train.end == s.validation.start - 14 * DAY
    assert s.train.start == ts(2022, 1, 1)
    assert [w.name for w in s] == ["train", "validation", "test"]
    assert s.to_json()["test"]["end"].startswith("2026-11-22")


def test_label_windows_never_cross_splits() -> None:
    s = make_splits(ts(2026, 12, 6))
    for earlier, later in ((s.train, s.validation), (s.validation, s.test)):
        assert earlier.end + s.purge_days * DAY <= later.start
    assert s.test.end + 14 * DAY <= s.crawl_date
    for w in s:
        anchors = w.anchors(14)
        assert anchors[0] == w.start and anchors[-1] <= w.end
        assert all(b - a == 14 * DAY for a, b in pairwise(anchors))


def test_minus_months_clamps_the_day() -> None:
    assert minus_months(datetime(2026, 5, 31, tzinfo=UTC), 3) == datetime(2026, 2, 28, tzinfo=UTC)
    assert minus_months(datetime(2026, 1, 15, tzinfo=UTC), 2) == datetime(2025, 11, 15, tzinfo=UTC)


def test_empty_train_window_is_rejected() -> None:
    with pytest.raises(ValueError, match="train"):
        make_splits(ts(2022, 3, 1), train_from=date(2022, 1, 1))
