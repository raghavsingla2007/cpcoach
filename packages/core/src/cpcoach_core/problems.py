"""Problem catalog as numpy arrays: tag vocabulary, divisions, index letters (PLAN.md §5.2-§5.4).

Both the ML pipeline (snapshot ``problems``/``contests`` tables) and the API (Postgres
``problems``/``contests``) turn their rows into ``ProblemRecord``s and build one
``ProblemCatalog``; everything downstream (skill model, candidates, features) only sees the
catalog's arrays, which is what keeps training and serving identical.

Problem identifiers are generic (``"1234A"`` in ML, ``problems.id`` in the API). Rows are in
**canonical order**, by (contest id, index) whatever the key type, so every deterministic
tie-break "by row" (candidate prefilters) is the same offline and online.
"""

from __future__ import annotations

import re
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

# The Codeforces algorithm tags, in a fixed order (the multi-hot feature columns and the skill
# model's per-tag parameters follow it). Meta tags starting with "*" (``*special``,
# ``*broken``) are not algorithm tags and are ignored, as are tags Codeforces adds later
# (until this list, and the exported feature spec, are updated together).
TAGS: tuple[str, ...] = (
    "2-sat",
    "binary search",
    "bitmasks",
    "brute force",
    "chinese remainder theorem",
    "combinatorics",
    "communication",
    "constructive algorithms",
    "data structures",
    "dfs and similar",
    "divide and conquer",
    "dp",
    "dsu",
    "expression parsing",
    "fft",
    "flows",
    "games",
    "geometry",
    "graph matchings",
    "graphs",
    "greedy",
    "hashing",
    "implementation",
    "interactive",
    "math",
    "matrices",
    "meet-in-the-middle",
    "number theory",
    "probabilities",
    "schedules",
    "shortest paths",
    "sortings",
    "string suffix structures",
    "strings",
    "ternary search",
    "trees",
    "two pointers",
)
TAG_INDEX: dict[str, int] = {t: i for i, t in enumerate(TAGS)}
N_TAGS = len(TAGS)

# Division codes (``ProblemCatalog.division``), parsed from the contest name.
DIVISIONS: tuple[str, ...] = ("div1", "div2", "div3", "div4", "div1+2")
DIV_UNKNOWN = 0  # 1 + DIVISIONS.index(name) otherwise
_DIV = re.compile(r"div\.?\s*([1-4])\b")
_INDEX_LETTERS = re.compile(r"^([A-Za-z]+)")

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]


def parse_division(name: str) -> str | None:
    """``div1``/``div2``/``div3``/``div4``, ``div1+2`` (combined and Global rounds), else None."""
    lowered = name.lower()
    divs = set(_DIV.findall(lowered))
    if "global round" in lowered or divs == {"1", "2"}:
        return "div1+2"
    if len(divs) == 1:
        return f"div{divs.pop()}"
    return None


def division_code(name: str | None) -> int:
    division = parse_division(name) if name else None
    return DIV_UNKNOWN if division is None else 1 + DIVISIONS.index(division)


def index_ordinal(index: str) -> float:
    """Position of the problem letter: ``A`` -> 0, ``B``/``B1``/``B2`` -> 1, ... (NaN if none)."""
    m = _INDEX_LETTERS.match(index)
    if m is None:
        return float("nan")
    value = 0
    for ch in m.group(1).upper():
        value = value * 26 + (ord(ch) - ord("A") + 1)
    return float(value - 1)


def tag_vector(tags: Iterable[str]) -> BoolArray:
    v = np.zeros(N_TAGS, dtype=np.bool_)
    for t in tags:
        i = TAG_INDEX.get(t)
        if i is not None:
            v[i] = True
    return v


@dataclass(frozen=True, slots=True)
class ProblemRecord[P: Hashable]:
    """One catalog problem as either storage layer provides it."""

    key: P
    contest_id: int | None
    index: str
    rating: int | None
    tags: Sequence[str]
    contest_name: str | None  # None if the contest is unknown (e.g. not in contest.list)
    contest_start: int | None  # Unix seconds


def _canonical(r: ProblemRecord[Hashable]) -> tuple[bool, int, str, str]:
    """(contest id, index); problems without a contest (acmsguru) last, by key."""
    return (r.contest_id is None, r.contest_id or 0, r.index, str(r.key))


@dataclass(frozen=True, slots=True)
class ProblemCatalog[P: Hashable]:
    """Column arrays over ``keys`` (row ``i`` describes ``keys[i]``)."""

    keys: tuple[P, ...]
    row: dict[P, int]
    rating: FloatArray  # NaN = unrated
    tags: BoolArray  # (n, N_TAGS) multi-hot
    contest_id: IntArray  # -1 = none
    index_ordinal: FloatArray
    division: npt.NDArray[np.int8]  # DIV_UNKNOWN or 1 + DIVISIONS.index(...)
    contest_start: FloatArray  # Unix seconds, NaN = unknown

    @classmethod
    def build(cls, records: Iterable[ProblemRecord[P]]) -> ProblemCatalog[P]:
        recs = sorted(records, key=_canonical)
        n = len(recs)
        tags = np.zeros((n, N_TAGS), dtype=np.bool_)
        for i, r in enumerate(recs):
            tags[i] = tag_vector(r.tags)
        keys = tuple(r.key for r in recs)
        row = {k: i for i, k in enumerate(keys)}
        if len(row) != n:
            raise ValueError("duplicate problem keys in catalog records")
        return cls(
            keys=keys,
            row=row,
            rating=np.array(
                [np.nan if r.rating is None else float(r.rating) for r in recs], dtype=np.float64
            ),
            tags=tags,
            contest_id=np.array(
                [-1 if r.contest_id is None else r.contest_id for r in recs], dtype=np.int64
            ),
            index_ordinal=np.array([index_ordinal(r.index) for r in recs], dtype=np.float64),
            division=np.array([division_code(r.contest_name) for r in recs], dtype=np.int8),
            contest_start=np.array(
                [np.nan if r.contest_start is None else float(r.contest_start) for r in recs],
                dtype=np.float64,
            ),
        )

    def __len__(self) -> int:
        return len(self.keys)

    def rows_of(self, keys: Iterable[P]) -> IntArray:
        """Row of every key (-1 for keys not in the catalog)."""
        return np.array([self.row.get(k, -1) for k in keys], dtype=np.int64)
