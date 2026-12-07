"""A handle's Codeforces rating over time, point-in-time (PLAN.md §5.2 R_u, §5.4 user features).

**Effective rating.** Since May 2020 a new account's *displayed* rating starts at 0 and its
first six rated contests add hidden bonuses (+500, +350, +250, +150, +100, +50) on top of the
performance change; the underlying rating starts at 1400. So after k < 6 contests the
displayed rating understates the account's strength by ``1400 - sum(first k bonuses)``. These
accounts are recognisable by ``old_rating == 0`` on their first rating change (before the
change the first change had ``old_rating`` 1500). ``effective`` ratings add that offset back,
so a new account's R_u is comparable to everybody else's.

All queries are **as of** a Unix time T: only changes with ``rated_at <= T`` count.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

# Hidden rating still to be added after k = 0..6 rated contests of a new-system account.
NEW_ACCOUNT_OFFSET: tuple[int, ...] = (1400, 900, 550, 300, 150, 50, 0)

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class RatingChangeRecord:
    contest_id: int
    rated_at: int  # Unix seconds
    old_rating: int
    new_rating: int


@dataclass(frozen=True, slots=True)
class RatingHistory:
    """Changes sorted by ``(rated_at, contest_id)``; ``effective`` = new rating + offset."""

    rated_at: npt.NDArray[np.int64]
    effective: FloatArray
    new_account: bool
    initial: float | None  # effective rating before the first change (None: no changes)

    @classmethod
    def build(cls, changes: Iterable[RatingChangeRecord]) -> RatingHistory:
        rows = sorted(changes, key=lambda c: (c.rated_at, c.contest_id))
        new_account = bool(rows) and rows[0].old_rating == 0
        effective = np.array([float(c.new_rating) for c in rows], dtype=np.float64)
        if new_account:
            k = np.arange(1, len(rows) + 1)
            offset = np.array(NEW_ACCOUNT_OFFSET, dtype=np.float64)
            effective = effective + offset[np.minimum(k, len(NEW_ACCOUNT_OFFSET) - 1)]
        return cls(
            rated_at=np.array([c.rated_at for c in rows], dtype=np.int64),
            effective=effective,
            new_account=new_account,
            initial=(
                None
                if not rows
                else float(NEW_ACCOUNT_OFFSET[0] if new_account else rows[0].old_rating)
            ),
        )

    def count_at(self, t: int) -> int:
        """Rated contests with ``rated_at <= t``."""
        return int(np.searchsorted(self.rated_at, t, side="right"))

    def rating_at(self, t: int) -> float | None:
        """Effective rating as of ``t``; None if unrated then."""
        n = self.count_at(t)
        return None if n == 0 else float(self.effective[n - 1])

    def ratings_at(self, times: npt.NDArray[np.int64]) -> FloatArray:
        """Vectorised ``rating_at`` (NaN where unrated)."""
        n = np.searchsorted(self.rated_at, times, side="right")
        out = np.full(len(times), np.nan, dtype=np.float64)
        rated = n > 0
        out[rated] = self.effective[n[rated] - 1]
        return out
