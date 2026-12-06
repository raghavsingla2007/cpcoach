from __future__ import annotations

import itertools
from collections.abc import AsyncIterator

import httpx
import pytest
import respx

from cpcoach_cf_client import (
    AsyncRateLimiter,
    CodeforcesAPIError,
    CodeforcesClient,
    CodeforcesNotFoundError,
    CodeforcesSchemaError,
    CodeforcesUnavailableError,
    RateLimiterTimeout,
)

from .conftest import FakeClock

BASE = "https://cf.test/api"

USER = {"handle": "alice", "rating": 1500, "maxRating": 1600, "rank": "specialist"}
SUBMISSION = {
    "id": 123,
    "contestId": 1900,
    "creationTimeSeconds": 1_700_000_000,
    "relativeTimeSeconds": 600,
    "problem": {"contestId": 1900, "index": "C", "name": "Tree", "rating": 1600, "tags": ["dp"]},
    "author": {"contestId": 1900, "members": [{"handle": "alice"}], "participantType": "PRACTICE"},
    "programmingLanguage": "C++20",
    "verdict": "OK",
    "passedTestCount": 30,
    "timeConsumedMillis": 46,
    "memoryConsumedBytes": 1024,
}


def ok(result: object) -> httpx.Response:
    return httpx.Response(200, json={"status": "OK", "result": result})


def failed(comment: str, status_code: int = 400) -> httpx.Response:
    return httpx.Response(status_code, json={"status": "FAILED", "comment": comment})


@pytest.fixture
async def client(clock: FakeClock) -> AsyncIterator[CodeforcesClient]:
    limiter = AsyncRateLimiter(2.1, clock=clock, sleep=clock.sleep)
    async with CodeforcesClient(
        base_url=BASE,
        limiter=limiter,
        max_attempts=4,
        backoff_base=1.0,
        sleep=clock.sleep,
        jitter=lambda: 1.0,  # deterministic: delay = full ceiling
    ) as cf:
        yield cf


@respx.mock
async def test_user_info_parses_and_joins_handles(client: CodeforcesClient) -> None:
    route = respx.get(f"{BASE}/user.info").mock(return_value=ok([USER, {**USER, "handle": "bob"}]))
    users = await client.user_info(["alice", "bob"])
    assert [u.handle for u in users] == ["alice", "bob"]
    assert users[0].max_rating == 1600
    assert route.calls.last.request.url.params["handles"] == "alice;bob"


async def test_user_info_empty_makes_no_call(client: CodeforcesClient) -> None:
    assert await client.user_info([]) == []


@respx.mock
async def test_user_status_params_and_parsing(client: CodeforcesClient) -> None:
    pending = {**SUBMISSION, "id": 124}
    del pending["verdict"]  # still judging
    route = respx.get(f"{BASE}/user.status").mock(return_value=ok([SUBMISSION, pending]))
    subs = await client.user_status("alice", from_=1, count=100)
    params = route.calls.last.request.url.params
    assert (params["handle"], params["from"], params["count"]) == ("alice", "1", "100")
    assert subs[0].problem.tags == ("dp",)
    assert subs[0].author.participant_type == "PRACTICE"
    assert subs[1].verdict is None


@respx.mock
async def test_bool_params_are_lowercase(client: CodeforcesClient) -> None:
    route = respx.get(f"{BASE}/contest.list").mock(return_value=ok([]))
    await client.contest_list(gym=False)
    assert route.calls.last.request.url.params["gym"] == "false"


@respx.mock
async def test_retries_5xx_then_succeeds_with_backoff(
    client: CodeforcesClient, clock: FakeClock
) -> None:
    route = respx.get(f"{BASE}/user.rating").mock(
        side_effect=[httpx.Response(502, text="Bad gateway"), httpx.Response(503), ok([])]
    )
    assert await client.user_rating("alice") == []
    assert route.call_count == 3
    # Backoff sleeps 1 s then 2 s; the limiter adds whatever is left of the 2.1 s spacing.
    assert 1.0 in clock.sleeps and 2.0 in clock.sleeps


@respx.mock
async def test_call_limit_exceeded_is_retried(client: CodeforcesClient) -> None:
    route = respx.get(f"{BASE}/user.rating").mock(
        side_effect=[failed("Call limit exceeded", 503), ok([])]
    )
    assert await client.user_rating("alice") == []
    assert route.call_count == 2


@respx.mock
async def test_html_outage_page_is_retried(client: CodeforcesClient) -> None:
    route = respx.get(f"{BASE}/contest.list").mock(
        side_effect=[
            httpx.Response(200, text="<html>Codeforces is temporarily unavailable"),
            ok([]),
        ]
    )
    assert await client.contest_list() == []
    assert route.call_count == 2


@respx.mock
async def test_transport_errors_exhaust_retries(client: CodeforcesClient) -> None:
    route = respx.get(f"{BASE}/user.rating").mock(side_effect=httpx.ConnectTimeout("boom"))
    with pytest.raises(CodeforcesUnavailableError) as info:
        await client.user_rating("alice")
    assert route.call_count == 4
    assert info.value.attempts == 4
    assert "ConnectTimeout" in info.value.last_reason


@respx.mock
async def test_not_found_is_not_retried(client: CodeforcesClient) -> None:
    route = respx.get(f"{BASE}/user.info").mock(
        return_value=failed("handles: User with handle nobody_xyz not found")
    )
    with pytest.raises(CodeforcesNotFoundError):
        await client.user_info(["nobody_xyz"])
    assert route.call_count == 1


@respx.mock
async def test_other_failed_is_api_error_without_retry(client: CodeforcesClient) -> None:
    route = respx.get(f"{BASE}/contest.ratingChanges").mock(
        return_value=failed("contestId: Rating changes are unavailable for this contest")
    )
    with pytest.raises(CodeforcesAPIError) as info:
        await client.contest_rating_changes(1)
    assert not isinstance(info.value, CodeforcesNotFoundError)
    assert route.call_count == 1


@respx.mock
async def test_schema_mismatch_raises_schema_error(client: CodeforcesClient) -> None:
    respx.get(f"{BASE}/user.info").mock(return_value=ok([{"rating": 1500}]))  # no handle
    with pytest.raises(CodeforcesSchemaError):
        await client.user_info(["alice"])


@respx.mock
async def test_every_attempt_goes_through_the_limiter(
    client: CodeforcesClient, clock: FakeClock
) -> None:
    starts: list[float] = []

    def record(request: httpx.Request) -> httpx.Response:
        starts.append(clock.now)
        return httpx.Response(503) if len(starts) < 3 else ok([])

    respx.get(f"{BASE}/user.rating").mock(side_effect=record)
    await client.user_rating("alice")
    gaps = [b - a for a, b in itertools.pairwise(starts)]
    assert all(gap >= 2.1 - 1e-9 for gap in gaps)


@respx.mock
async def test_limiter_timeout_propagates(clock: FakeClock) -> None:
    limiter = AsyncRateLimiter(10.0, max_wait=1.0, clock=clock, sleep=clock.sleep)
    respx.get(f"{BASE}/user.rating").mock(return_value=ok([]))
    async with CodeforcesClient(base_url=BASE, limiter=limiter, sleep=clock.sleep) as cf:
        await cf.user_rating("alice")
        with pytest.raises(RateLimiterTimeout):
            await cf.user_rating("alice")


def test_max_attempts_must_be_positive() -> None:
    with pytest.raises(ValueError):
        CodeforcesClient(max_attempts=0)


@respx.mock
async def test_call_raw_returns_unvalidated_result(client: CodeforcesClient) -> None:
    payload = [{"handle": "alice", "someNewField": {"kept": True}}]
    route = respx.get(f"{BASE}/user.ratedList").mock(return_value=ok(payload))
    result = await client.call_raw("user.ratedList", {"activeOnly": "false"})
    assert result == payload
    assert route.calls.last.request.url.params["activeOnly"] == "false"


@respx.mock
async def test_call_raw_maps_not_found(client: CodeforcesClient) -> None:
    respx.get(f"{BASE}/user.status").mock(
        return_value=failed("handle: User with handle ghost not found")
    )
    with pytest.raises(CodeforcesNotFoundError):
        await client.call_raw("user.status", {"handle": "ghost"})


async def test_read_timeout_overrides_only_read_phase() -> None:
    async with CodeforcesClient(timeout=20.0, read_timeout=300.0) as cf:
        timeout = cf._http.timeout
        assert (timeout.connect, timeout.read) == (20.0, 300.0)
