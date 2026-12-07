"""Time-based splits relative to the crawl date C (PLAN.md §5.5). Never random.

=========== ===================================================== (anchor window, inclusive)
Test        [C - 3 months - 14 d, C - 14 d]
Validation  [test_start - 14 d - 2 months, test_start - 14 d]
Train       [train_from (2022-01-01), val_start - 14 d]
=========== =====================================================

The 14-day purge gap equals the label window, so the label window (T, T + 14 d] of an anchor in
one split never reaches into the next split's anchors, and the test labels end before C.
Months are calendar months (day clamped to the month's length).
"""

from __future__ import annotations

import calendar
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

DAY = 86_400


def minus_months(t: datetime, months: int) -> datetime:
    y, m = divmod(t.year * 12 + (t.month - 1) - months, 12)
    day = min(t.day, calendar.monthrange(y, m + 1)[1])
    return t.replace(year=y, month=m + 1, day=day)


@dataclass(frozen=True)
class Window:
    name: str
    start: int  # Unix seconds, inclusive
    end: int  # Unix seconds, inclusive

    def anchors(self, step_days: int) -> list[int]:
        """Anchors from ``start`` every ``step_days`` while <= ``end``."""
        return list(range(self.start, self.end + 1, step_days * DAY))

    def to_json(self) -> dict[str, Any]:
        return {"start": _iso(self.start), "end": _iso(self.end)}


@dataclass(frozen=True)
class Splits:
    crawl_date: int
    purge_days: int
    train: Window
    validation: Window
    test: Window

    def __iter__(self) -> Iterator[Window]:
        return iter((self.train, self.validation, self.test))

    def to_json(self) -> dict[str, Any]:
        return {
            "crawl_date": _iso(self.crawl_date),
            "purge_days": self.purge_days,
            **{w.name: w.to_json() for w in self},
        }


def make_splits(
    crawl_date_ts: int,
    *,
    test_months: int = 3,
    validation_months: int = 2,
    purge_days: int = 14,
    train_from: date = date(2022, 1, 1),
) -> Splits:
    c = datetime.fromtimestamp(crawl_date_ts, UTC)
    gap = timedelta(days=purge_days)
    test_end = c - gap
    test_start = minus_months(c, test_months) - gap
    val_end = test_start - gap
    val_start = minus_months(val_end, validation_months)
    train_end = val_start - gap
    train_start = datetime(train_from.year, train_from.month, train_from.day, tzinfo=UTC)
    if not train_start < train_end:
        raise ValueError("train window is empty")
    return Splits(
        crawl_date=crawl_date_ts,
        purge_days=purge_days,
        train=Window("train", _ts(train_start), _ts(train_end)),
        validation=Window("validation", _ts(val_start), _ts(val_end)),
        test=Window("test", _ts(test_start), _ts(test_end)),
    )


def _ts(t: datetime) -> int:
    return int(t.timestamp())


def _iso(ts: int) -> str:
    return datetime.fromtimestamp(ts, UTC).isoformat()
