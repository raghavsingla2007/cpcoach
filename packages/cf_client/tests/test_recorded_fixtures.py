"""Parse real (recorded, trimmed) Codeforces responses through the client.

Fixtures live in ``fixtures/cf/`` and were captured once by ``scripts/record_fixtures.py``; see
``fixtures/cf/manifest.json`` for the request params and trimming of each file. Every test runs
under ``respx.mock``, which rejects any unmocked request, so nothing here touches the network.
"""

from __future__ import annotations

import itertools
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import pytest
import respx

from cpcoach_cf_client import (
    DEFAULT_BASE_URL,
    AsyncRateLimiter,
    CodeforcesClient,
    CodeforcesNotFoundError,
)

from .conftest import FIXTURES_DIR, FakeClock, fixture_body, fixture_meta, fixture_response

BASE = DEFAULT_BASE_URL
MAX_TOTAL_FIXTURE_BYTES = 1_000_000


@pytest.fixture
async def client(clock: FakeClock) -> AsyncIterator[CodeforcesClient]:
    limiter = AsyncRateLimiter(2.1, clock=clock, sleep=clock.sleep)
    async with CodeforcesClient(limiter=limiter, sleep=clock.sleep, jitter=lambda: 1.0) as cf:
        yield cf


def mock_fixture(name: str) -> respx.Route:
    """Mock the fixture's endpoint, matching only the exact query params it was recorded with."""
    meta = fixture_meta(name)
    return respx.get(f"{BASE}/{meta['method']}", params=meta["params"]).mock(
        return_value=fixture_response(name)
    )


async def _replay(name: str, client: CodeforcesClient) -> Any:
    mock_fixture(name)
    return await CALLS[name](client)


CALLS: dict[str, Callable[[CodeforcesClient], Awaitable[Any]]] = {
    "user.info.json": lambda cf: cf.user_info(["tourist"]),
    "user.status.json": lambda cf: cf.user_status("tourist", from_=1, count=500),
    "user.rating.json": lambda cf: cf.user_rating("tourist"),
    "problemset.problems.json": lambda cf: cf.problemset_problems(),
    "contest.list.json": lambda cf: cf.contest_list(gym=False),
    "contest.ratingChanges.json": lambda cf: cf.contest_rating_changes(2279),
}


# ------------------------------------------------------------------ fixture hygiene
def test_manifest_lists_every_fixture_file() -> None:
    on_disk = {p.name for p in FIXTURES_DIR.glob("*.json")} - {"manifest.json"}
    assert on_disk == set(fixture_body("manifest.json")["files"])
    assert set(CALLS) | {"user.info.not_found.json"} == on_disk


def test_fixtures_stay_small() -> None:
    total = sum(p.stat().st_size for p in FIXTURES_DIR.iterdir() if p.is_file())
    assert total < MAX_TOTAL_FIXTURE_BYTES


@pytest.mark.parametrize("name", sorted(CALLS))
@respx.mock
async def test_client_sends_recorded_params_and_parses(name: str, client: CodeforcesClient) -> None:
    route = mock_fixture(name)
    result = await CALLS[name](client)
    assert route.call_count == 1  # params matched exactly; no retries
    raw = fixture_body(name)["result"]
    expected_len = len(raw["problems"]) if isinstance(raw, dict) else len(raw)
    parsed_len = len(result.problems) if hasattr(result, "problems") else len(result)
    assert parsed_len == expected_len


# ------------------------------------------------------------------ per-method parsing
@respx.mock
async def test_user_info(client: CodeforcesClient) -> None:
    [user] = await _replay("user.info.json", client)
    assert user.handle == "tourist"
    assert user.rating == 3408
    assert user.max_rating == 4009
    assert (user.rank, user.max_rank) == ("legendary grandmaster", "tourist")
    assert user.friend_of_count > 0
    assert user.registration_time_seconds is not None
    assert user.last_online_time_seconds is not None
    assert user.registration_time_seconds < user.last_online_time_seconds
    # Unmodelled fields (firstName, avatar, ...) are ignored, not rejected.
    assert not hasattr(user, "first_name")


@respx.mock
async def test_user_status(client: CodeforcesClient) -> None:
    subs = await _replay("user.status.json", client)
    # result[0] is the hand-crafted in-queue submission (see manifest): no verdict yet.
    pending, judged = subs[0], subs[1:]
    assert pending.verdict is None
    assert pending.passed_test_count == 0
    assert all(s.verdict is not None for s in judged)

    ids = [s.id for s in subs]
    assert ids == sorted(ids, reverse=True)  # newest first
    assert all(any(m.handle == "tourist" for m in s.author.members) for s in subs)
    assert {s.verdict for s in judged} >= {
        "OK",
        "WRONG_ANSWER",
        "TIME_LIMIT_EXCEEDED",
        "RUNTIME_ERROR",
        "COMPILATION_ERROR",
        "SKIPPED",
    }
    assert {s.author.participant_type for s in subs} >= {
        "CONTESTANT",
        "PRACTICE",
        "OUT_OF_COMPETITION",
    }
    assert {s.testset for s in subs} >= {"TESTS", "PRETESTS"}
    assert any(s.problem.rating is None for s in subs)
    assert all(isinstance(s.problem.tags, tuple) for s in subs)
    assert all(s.contest_id == s.problem.contest_id for s in subs)


@respx.mock
async def test_user_rating_history_is_contiguous(client: CodeforcesClient) -> None:
    changes = await _replay("user.rating.json", client)
    assert changes[0].old_rating == 0  # first rated contest
    for prev, cur in itertools.pairwise(changes):
        assert cur.old_rating == prev.new_rating
        assert cur.rating_update_time_seconds > prev.rating_update_time_seconds
    assert all(c.handle == "tourist" for c in changes)


@respx.mock
async def test_problemset_problems(client: CodeforcesClient) -> None:
    catalog = await _replay("problemset.problems.json", client)
    problem_keys = [(p.contest_id, p.index) for p in catalog.problems]
    stat_keys = [(s.contest_id, s.index) for s in catalog.problem_statistics]
    assert len(set(problem_keys)) == len(problem_keys)
    assert sorted(stat_keys) == sorted(problem_keys)
    assert all(s.solved_count >= 0 for s in catalog.problem_statistics)

    assert any(p.rating is None for p in catalog.problems)  # unrated (e.g. fresh round)
    assert any(p.rating is not None for p in catalog.problems)
    assert any(p.tags == () for p in catalog.problems)
    assert any("*special" in p.tags for p in catalog.problems)
    assert any(p.index[-1].isdigit() for p in catalog.problems)  # e.g. "G2"
    assert any(isinstance(p.points, float) for p in catalog.problems)
    assert any(p.points is None for p in catalog.problems)


@respx.mock
async def test_contest_list(client: CodeforcesClient) -> None:
    contests = await _replay("contest.list.json", client)
    assert {c.type for c in contests} == {"CF", "ICPC", "IOI"}
    phases = {c.phase for c in contests}
    assert {"BEFORE", "FINISHED"} <= phases
    for c in contests:
        assert c.duration_seconds > 0
        assert c.relative_time_seconds is not None
        # Upcoming contests have negative relative time; started ones non-negative.
        assert (c.relative_time_seconds < 0) == (c.phase == "BEFORE")
    assert 2279 in {c.id for c in contests}  # the contest.ratingChanges fixture's contest


@respx.mock
async def test_contest_rating_changes(client: CodeforcesClient) -> None:
    changes = await _replay("contest.ratingChanges.json", client)
    contest_id = int(fixture_meta("contest.ratingChanges.json")["params"]["contestId"])
    assert {c.contest_id for c in changes} == {contest_id}
    assert len({c.contest_name for c in changes}) == 1
    ranks = [c.rank for c in changes]
    assert ranks == sorted(ranks)
    assert ranks[0] == 1
    assert any(c.handle == "tourist" for c in changes)
    assert any(c.new_rating > c.old_rating for c in changes)
    assert any(c.new_rating < c.old_rating for c in changes)

    contest_names = {c["id"]: c["name"] for c in fixture_body("contest.list.json")["result"]}
    assert changes[0].contest_name == contest_names[contest_id]


# ------------------------------------------------------------------ errors
@respx.mock
async def test_recorded_not_found_maps_to_not_found_error(client: CodeforcesClient) -> None:
    name = "user.info.not_found.json"
    meta = fixture_meta(name)
    assert meta["http_status"] == 400
    route = mock_fixture(name)
    missing = meta["params"]["handles"]

    with pytest.raises(CodeforcesNotFoundError) as info:
        await client.user_info([missing])

    assert route.call_count == 1  # not retried
    assert info.value.method == "user.info"
    assert missing in info.value.comment
    assert info.value.comment == fixture_body(name)["comment"]
