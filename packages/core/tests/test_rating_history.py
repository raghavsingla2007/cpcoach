"""core.rating_history: effective ratings (new-account offsets) as of T."""

from __future__ import annotations

import numpy as np

from cpcoach_core.rating_history import NEW_ACCOUNT_OFFSET, RatingChangeRecord, RatingHistory


def rc(cid: int, t: int, old: int, new: int) -> RatingChangeRecord:
    return RatingChangeRecord(contest_id=cid, rated_at=t, old_rating=old, new_rating=new)


def test_new_account_offsets_are_added_back_for_six_contests() -> None:
    # Displayed ratings of a new account whose true rating stays ~1400.
    shown = [500, 850, 1100, 1250, 1350, 1400, 1410]
    changes = [rc(i, 100 * (i + 1), 0 if i == 0 else shown[i - 1], s) for i, s in enumerate(shown)]
    h = RatingHistory.build(reversed(changes))  # input order does not matter
    assert h.new_account and h.initial == 1400
    assert h.effective.tolist() == [1400, 1400, 1400, 1400, 1400, 1400, 1410]
    assert NEW_ACCOUNT_OFFSET[-1] == 0


def test_old_account_is_taken_as_is() -> None:
    h = RatingHistory.build([rc(1, 100, 1500, 1620), rc(2, 200, 1620, 1580)])
    assert not h.new_account and h.initial == 1500
    assert h.effective.tolist() == [1620, 1580]


def test_rating_as_of() -> None:
    h = RatingHistory.build([rc(1, 100, 1500, 1620), rc(2, 200, 1620, 1580)])
    assert h.rating_at(99) is None
    assert h.rating_at(100) == 1620  # inclusive
    assert h.rating_at(199) == 1620
    assert h.rating_at(10**10) == 1580
    assert h.count_at(150) == 1
    got = h.ratings_at(np.array([50, 100, 250], dtype=np.int64))
    assert np.isnan(got[0]) and got[1:].tolist() == [1620, 1580]


def test_empty_history() -> None:
    h = RatingHistory.build([])
    assert h.initial is None and h.rating_at(10**10) is None and h.count_at(10**10) == 0
    assert np.isnan(h.ratings_at(np.array([1], dtype=np.int64))).all()
