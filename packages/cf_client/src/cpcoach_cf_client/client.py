"""Typed async Codeforces API client.

Every request first waits on the shared ``AsyncRateLimiter`` (retries included), so the client
never exceeds the configured rate. Responses use the envelope
``{"status": "OK" | "FAILED", "result" | "comment": ...}``.

Retry policy (at most ``max_attempts`` tries, exponential backoff with jitter):

* retried: network/timeout errors, HTTP 5xx, non-JSON bodies (e.g. the "Codeforces is temporarily
  unavailable" HTML page) and ``FAILED`` + "Call limit exceeded";
* not retried: ``FAILED`` + "not found" (``CodeforcesNotFoundError``), any other ``FAILED``
  (``CodeforcesAPIError``), schema mismatches (``CodeforcesSchemaError``) and limiter timeouts
  (``RateLimiterTimeout``).
"""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Callable, Mapping, Sequence
from types import TracebackType
from typing import Any, Self, TypeVar

import httpx
from pydantic import TypeAdapter, ValidationError

from .errors import (
    CodeforcesAPIError,
    CodeforcesNotFoundError,
    CodeforcesSchemaError,
    CodeforcesUnavailableError,
)
from .limiter import AsyncRateLimiter, Sleep
from .models import Contest, ProblemsetProblems, RatingChange, Submission, User

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://codeforces.com/api"
DEFAULT_USER_AGENT = "CPCoach/0.1 (+https://github.com/raghavsingla2007/cpcoach)"
DEFAULT_TIMEOUT_SECONDS = 60.0

T = TypeVar("T")

_USERS = TypeAdapter(list[User])
_SUBMISSIONS = TypeAdapter(list[Submission])
_RATING_CHANGES = TypeAdapter(list[RatingChange])
_CONTESTS = TypeAdapter(list[Contest])
_PROBLEMSET = TypeAdapter(ProblemsetProblems)


class _RetryableError(Exception):
    """Internal: a failure worth retrying (reason is kept for the final error)."""


class CodeforcesClient:
    """Async client for the Codeforces API methods CPCoach needs.

    Use as an async context manager, or call ``aclose()``. Pass a shared ``limiter`` so that all
    clients in a process respect one global rate; a default limiter is created otherwise.
    """

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_BASE_URL,
        limiter: AsyncRateLimiter | None = None,
        http_client: httpx.AsyncClient | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        read_timeout: float | None = None,
        user_agent: str = DEFAULT_USER_AGENT,
        max_attempts: int = 4,
        backoff_base: float = 1.0,
        backoff_max: float = 30.0,
        sleep: Sleep = asyncio.sleep,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.limiter = limiter if limiter is not None else AsyncRateLimiter()
        self._owns_http = http_client is None
        self._http = http_client or httpx.AsyncClient(
            # ``read_timeout`` overrides only the read phase (large ratedList/user.status bodies).
            timeout=httpx.Timeout(timeout, read=read_timeout if read_timeout else timeout),
            headers={"User-Agent": user_agent, "Accept": "application/json"},
        )
        self._base_url = base_url.rstrip("/")
        self._max_attempts = max_attempts
        self._backoff_base = backoff_base
        self._backoff_max = backoff_max
        self._sleep = sleep
        self._jitter = jitter

    # ------------------------------------------------------------------ lifecycle
    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    # ------------------------------------------------------------------ API methods
    async def user_info(self, handles: Sequence[str]) -> list[User]:
        """``user.info`` for one or more handles (batched with ``;``)."""
        if not handles:
            return []
        result = await self._call("user.info", {"handles": ";".join(handles)})
        return self._parse("user.info", _USERS, result)

    async def user_status(
        self, handle: str, *, from_: int | None = None, count: int | None = None
    ) -> list[Submission]:
        """``user.status``: submissions newest first. Omit ``count`` to fetch all of them."""
        params: dict[str, str] = {"handle": handle}
        if from_ is not None:
            params["from"] = str(from_)
        if count is not None:
            params["count"] = str(count)
        result = await self._call("user.status", params)
        return self._parse("user.status", _SUBMISSIONS, result)

    async def user_rating(self, handle: str) -> list[RatingChange]:
        """``user.rating``: the handle's rating history, oldest first."""
        result = await self._call("user.rating", {"handle": handle})
        return self._parse("user.rating", _RATING_CHANGES, result)

    async def user_rated_list(
        self, *, active_only: bool = False, include_retired: bool = False
    ) -> list[User]:
        """``user.ratedList``: every rated user (large response; used by the crawler)."""
        params = {
            "activeOnly": _bool(active_only),
            "includeRetired": _bool(include_retired),
        }
        result = await self._call("user.ratedList", params)
        return self._parse("user.ratedList", _USERS, result)

    async def problemset_problems(self) -> ProblemsetProblems:
        """``problemset.problems``: all problems plus solved counts."""
        result = await self._call("problemset.problems", {})
        return self._parse("problemset.problems", _PROBLEMSET, result)

    async def contest_list(self, *, gym: bool = False) -> list[Contest]:
        """``contest.list``."""
        result = await self._call("contest.list", {"gym": _bool(gym)})
        return self._parse("contest.list", _CONTESTS, result)

    async def contest_rating_changes(self, contest_id: int) -> list[RatingChange]:
        """``contest.ratingChanges``: every rated participant's change for one contest."""
        result = await self._call("contest.ratingChanges", {"contestId": str(contest_id)})
        return self._parse("contest.ratingChanges", _RATING_CHANGES, result)

    async def call_raw(self, method: str, params: Mapping[str, str] | None = None) -> Any:
        """Call any method and return its ``result`` payload as decoded JSON, unvalidated.

        Same limiter, retries and error mapping as the typed methods. Used by the training
        crawler, which stores responses verbatim so no field is lost before the dataset build.
        """
        return await self._call(method, params or {})

    # ------------------------------------------------------------------ internals
    async def _call(self, method: str, params: Mapping[str, str]) -> Any:
        last_reason = "no attempt made"
        for attempt in range(1, self._max_attempts + 1):
            await self.limiter.acquire()
            try:
                return await self._request_once(method, params)
            except _RetryableError as exc:
                last_reason = str(exc)
            if attempt < self._max_attempts:
                delay = self._backoff_delay(attempt)
                logger.warning(
                    "codeforces call failed; retrying",
                    extra={
                        "cf_method": method,
                        "attempt": attempt,
                        "reason": last_reason,
                        "retry_in_s": round(delay, 2),
                    },
                )
                await self._sleep(delay)
        raise CodeforcesUnavailableError(method, self._max_attempts, last_reason)

    async def _request_once(self, method: str, params: Mapping[str, str]) -> Any:
        try:
            response = await self._http.get(f"{self._base_url}/{method}", params=dict(params))
        except httpx.TransportError as exc:  # connect/read errors and timeouts
            raise _RetryableError(f"{type(exc).__name__}: {exc}") from exc

        try:
            body = response.json()
        except ValueError:
            # Codeforces serves an HTML page when it is down or overloaded.
            raise _RetryableError(f"HTTP {response.status_code}, non-JSON body") from None

        if not isinstance(body, dict) or "status" not in body:
            if response.status_code >= 500:
                raise _RetryableError(f"HTTP {response.status_code}")
            raise CodeforcesSchemaError(method, "missing 'status' envelope")

        if body["status"] == "OK":
            if "result" not in body:
                raise CodeforcesSchemaError(method, "status OK without 'result'")
            return body["result"]

        comment = str(body.get("comment", ""))
        lowered = comment.lower()
        if "call limit exceeded" in lowered:
            raise _RetryableError(f"call limit exceeded (HTTP {response.status_code})")
        if response.status_code >= 500:
            raise _RetryableError(f"HTTP {response.status_code}: {comment}")
        if "not found" in lowered:
            raise CodeforcesNotFoundError(method, comment)
        raise CodeforcesAPIError(method, comment)

    def _backoff_delay(self, attempt: int) -> float:
        """Exponential backoff with jitter: a random value in [0.5, 1.0] x base * 2^(n-1)."""
        ceiling = min(self._backoff_max, self._backoff_base * 2.0 ** (attempt - 1))
        return ceiling * (0.5 + 0.5 * self._jitter())

    @staticmethod
    def _parse(method: str, adapter: TypeAdapter[T], result: Any) -> T:
        try:
            return adapter.validate_python(result)
        except ValidationError as exc:
            raise CodeforcesSchemaError(method, str(exc)) from exc


def _bool(value: bool) -> str:
    return "true" if value else "false"
