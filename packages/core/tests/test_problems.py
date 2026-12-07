"""core.problems: tag vocabulary, division parsing, index letters, catalog arrays."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cpcoach_core.problems import (
    DIV_UNKNOWN,
    DIVISIONS,
    N_TAGS,
    TAG_INDEX,
    TAGS,
    ProblemCatalog,
    ProblemRecord,
    division_code,
    index_ordinal,
    parse_division,
    tag_vector,
)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Codeforces Round 900 (Div. 2)", "div2"),
        ("Codeforces Round #640 (Div. 4)", "div4"),
        ("Educational Codeforces Round 150 (Rated for Div. 2)", "div2"),
        ("Codeforces Round 889 (Div. 1)", "div1"),
        ("Codeforces Round (Div. 1 + Div. 2)", "div1+2"),
        ("Codeforces Global Round 23", "div1+2"),
        ("Codeforces Round 1000 (Div. 3)", "div3"),
        ("Kotlin Heroes: Episode 9", None),
        ("April Fools Day Contest 2024", None),
    ],
)
def test_parse_division(name: str, expected: str | None) -> None:
    assert parse_division(name) == expected


def test_division_codes() -> None:
    assert division_code(None) == DIV_UNKNOWN == 0
    assert division_code("Codeforces Round (Div. 2)") == 1 + DIVISIONS.index("div2")


def test_index_ordinal() -> None:
    assert index_ordinal("A") == 0
    assert index_ordinal("B1") == index_ordinal("B2") == 1
    assert index_ordinal("Z") == 25
    assert math.isnan(index_ordinal("1"))


def test_tag_vocabulary() -> None:
    assert len(TAGS) == N_TAGS == 37 and len(set(TAGS)) == N_TAGS
    assert list(TAGS) == sorted(TAGS)
    assert not any(t.startswith("*") for t in TAGS)
    v = tag_vector(["dp", "*special", "unknown-new-tag", "dp"])
    assert v.sum() == 1 and v[TAG_INDEX["dp"]]


def test_catalog_build() -> None:
    cat = ProblemCatalog.build(
        [
            ProblemRecord(10, 1, "A", 800, ["math"], "Codeforces Round (Div. 2)", 1_000),
            ProblemRecord(11, None, "B", None, [], None, None),
        ]
    )
    assert len(cat) == 2 and cat.row == {10: 0, 11: 1}
    assert cat.rating[0] == 800 and np.isnan(cat.rating[1])
    assert cat.tags[0, TAG_INDEX["math"]] and not cat.tags[1].any()
    assert cat.contest_id.tolist() == [1, -1]
    assert cat.division.tolist() == [1 + DIVISIONS.index("div2"), DIV_UNKNOWN]
    assert cat.contest_start[0] == 1_000 and np.isnan(cat.contest_start[1])
    assert cat.rows_of([11, 99, 10]).tolist() == [1, -1, 0]
    # Rows are in canonical (contest id, index) order whatever the keys and input order.
    a = ProblemCatalog.build(
        [
            ProblemRecord("10A", 10, "A", None, [], None, None),
            ProblemRecord("9B", 9, "B", None, [], None, None),
            ProblemRecord("9A", 9, "A", None, [], None, None),
        ]
    )
    b = ProblemCatalog.build(
        [
            ProblemRecord(3, 9, "A", None, [], None, None),
            ProblemRecord(1, 10, "A", None, [], None, None),
            ProblemRecord(2, 9, "B", None, [], None, None),
        ]
    )
    assert a.keys == ("9A", "9B", "10A") and b.keys == (3, 2, 1)
    with pytest.raises(ValueError, match="duplicate"):
        ProblemCatalog.build([ProblemRecord(1, 1, "A", None, [], None, None)] * 2)
