"""Hand-made Codeforces fixtures for crawler tests, served through respx (no network).

``ml/tests`` is not a package (it would clash with ``packages/*/tests`` under pytest's importlib
mode), so test modules reach these helpers through fixtures rather than imports.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from cpcoach_cf_client import AsyncRateLimiter, CodeforcesClient
from cpcoach_ml.crawl.config import Band, CrawlConfig, SampleConfig

BASE = "https://cf.test/api"
NOW = 1_790_000_000  # crawl start used by every test (Sept 2026)
DAY = 86_400


def ok(result: object) -> httpx.Response:
    return httpx.Response(200, json={"status": "OK", "result": result})


def failed(comment: str, status_code: int = 400) -> httpx.Response:
    return httpx.Response(status_code, json={"status": "FAILED", "comment": comment})


def user(handle: str, rating: int, *, online_days_ago: int = 1) -> dict[str, Any]:
    return {
        "handle": handle,
        "rating": rating,
        "maxRating": rating + 50,
        "rank": "x",
        "lastOnlineTimeSeconds": NOW - online_days_ago * DAY,
        "registrationTimeSeconds": NOW - 3000 * DAY,
        "contribution": 0,
        "friendOfCount": 0,
    }


def contest(cid: int, start: int, phase: str = "FINISHED") -> dict[str, Any]:
    return {
        "id": cid,
        "name": f"Round {cid}",
        "type": "CF",
        "phase": phase,
        "frozen": False,
        "durationSeconds": 7200,
        "startTimeSeconds": start,
    }


def rating_change(cid: int, handle: str, rank: int) -> dict[str, Any]:
    return {
        "contestId": cid,
        "contestName": f"Round {cid}",
        "handle": handle,
        "rank": rank,
        "ratingUpdateTimeSeconds": NOW - 10 * DAY,
        "oldRating": 1500,
        "newRating": 1510,
    }


def submission(sid: int, handle: str) -> dict[str, Any]:
    return {
        "id": sid,
        "contestId": 101,
        "creationTimeSeconds": NOW - 5 * DAY,
        "relativeTimeSeconds": 600,
        "problem": {"contestId": 101, "index": "A", "name": "P", "rating": 800, "tags": ["math"]},
        "author": {
            "contestId": 101,
            "members": [{"handle": handle}],
            "participantType": "PRACTICE",
        },
        "programmingLanguage": "C++20",
        "verdict": "OK",
    }


@dataclass
class FakeCodeforces:
    """In-memory Codeforces: dispatches respx requests and logs every call."""

    users: list[dict[str, Any]]
    contests: list[dict[str, Any]]
    rating_changes: dict[int, list[dict[str, Any]]]
    no_rating_changes: set[int] = field(default_factory=set)
    not_found_handles: set[str] = field(default_factory=set)
    unavailable_handles: set[str] = field(default_factory=set)  # always 503
    calls: list[tuple[str, str | None]] = field(default_factory=list)
    on_call: Callable[[str, str | None], None] | None = None

    def calls_for(self, method: str) -> list[str | None]:
        return [k for m, k in self.calls if m == method]

    def handle(self, request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        params = request.url.params
        key = params.get("handle") or params.get("contestId")
        self.calls.append((method, key))
        if self.on_call is not None:
            self.on_call(method, key)
        if method == "user.ratedList":
            return ok(self.users)
        if method == "contest.list":
            return ok(self.contests)
        if method == "problemset.problems":
            return ok({"problems": [], "problemStatistics": []})
        if method == "contest.ratingChanges":
            cid = int(params["contestId"])
            if cid in self.no_rating_changes:
                return failed("contestId: Rating changes are unavailable for this contest")
            return ok(self.rating_changes.get(cid, []))
        if method == "user.status":
            h = params["handle"]
            if h in self.not_found_handles:
                return failed(f"handle: User with handle {h} not found")
            if h in self.unavailable_handles:
                return httpx.Response(
                    503, text="<html>Codeforces is temporarily unavailable</html>"
                )
            return ok([submission(1000 + len(self.calls), h)])
        return httpx.Response(404)


def make_world() -> FakeCodeforces:
    """12 users over 3 bands; contests 101-105 eligible (104 has no rating changes)."""
    ratings = [1000, 1100, 1150, 1300, 1350, 1400, 1450, 1500, 1800, 1900, 2000, 2200]
    users = [user(f"u{i:02d}", r) for i, r in enumerate(ratings)]
    users.append(user("offline", 1400, online_days_ago=400))  # offline > 6 months
    users.append(user("newbie", 1400))  # only 1 rated contest
    users.append({"handle": "unrated"})  # no rating at all
    contests = [
        contest(50, 1_500_000_000),  # 2017: before contests.since
        *(contest(cid, NOW - (106 - cid) * 30 * DAY) for cid in range(101, 106)),
        contest(106, NOW + DAY, phase="BEFORE"),
    ]
    regulars = [u["handle"] for u in users[:12]] + ["offline"]
    changes = {
        cid: [rating_change(cid, h, i + 1) for i, h in enumerate(regulars)]
        for cid in (101, 102, 103, 105)
    }
    changes[105].append(rating_change(105, "newbie", 99))
    return FakeCodeforces(
        users=users, contests=contests, rating_changes=changes, no_rating_changes={104}
    )


@pytest.fixture
def world() -> FakeCodeforces:
    return make_world()


@pytest.fixture
def now() -> int:
    return NOW


def make_config(tmp_path: Path, **overrides: Any) -> CrawlConfig:
    cfg = CrawlConfig(
        out_dir=tmp_path / "raw",
        dryrun_out_dir=tmp_path / "raw-dryrun",
        min_interval_seconds=2.1,
        timeout_seconds=30,
        read_timeout_seconds=300,
        max_item_attempts=2,
        abort_after_consecutive_failures=50,
        progress_every_seconds=3600,
        rated_list_active_only=False,
        rated_list_include_retired=False,
        contests_since=date(2019, 1, 1),
        sample=SampleConfig(
            size=8,
            seed=7,
            min_rated_contests=2,
            online_within_days=183,
            bands=(
                Band("low", None, 1200, 0.25),
                Band("mid", 1200, 1600, 0.5),
                Band("high", 1600, None, 0.25),
            ),
        ),
    )
    return replace(cfg, **overrides)


@pytest.fixture
def config(tmp_path: Path) -> CrawlConfig:
    return make_config(tmp_path)


async def _no_sleep(_: float) -> None:
    await asyncio.sleep(0)


@pytest.fixture
async def cf_client(world: FakeCodeforces) -> AsyncIterator[CodeforcesClient]:
    """A real CodeforcesClient (limiter + retries) whose HTTP layer is mocked by respx."""
    with respx.mock(base_url=BASE, assert_all_called=False) as router:
        router.route().mock(side_effect=world.handle)
        limiter = AsyncRateLimiter(2.1, sleep=_no_sleep)
        async with CodeforcesClient(
            base_url=BASE, limiter=limiter, max_attempts=2, sleep=_no_sleep
        ) as client:
            yield client
