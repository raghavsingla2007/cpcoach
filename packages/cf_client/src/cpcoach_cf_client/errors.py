"""Exception hierarchy for the Codeforces client.

Callers (API, crawler, nightly job) should only need to catch these:

* ``CodeforcesNotFoundError``     -> handle/contest does not exist (API: 404). Never retried.
* ``CodeforcesAPIError``          -> other ``status: FAILED`` responses. Never retried.
* ``CodeforcesSchemaError``       -> response did not match the expected models. Never retried.
* ``CodeforcesUnavailableError``  -> network errors, 5xx, non-JSON bodies or "Call limit exceeded"
                                     that persisted after all retries (API: 503).
* ``RateLimiterTimeout``          -> the local limiter would make the caller wait longer than its
                                     ``max_wait`` (API: 503 with ``Retry-After``).
"""

from __future__ import annotations


class CodeforcesError(Exception):
    """Base class for every error raised by this package."""


class CodeforcesAPIError(CodeforcesError):
    """Codeforces answered ``status: FAILED`` with a non-retryable comment."""

    def __init__(self, method: str, comment: str) -> None:
        super().__init__(f"{method}: {comment}")
        self.method = method
        self.comment = comment


class CodeforcesNotFoundError(CodeforcesAPIError):
    """The requested handle/contest/etc. does not exist."""


class CodeforcesSchemaError(CodeforcesError):
    """The response body did not match the expected schema."""

    def __init__(self, method: str, detail: str) -> None:
        super().__init__(f"{method}: unexpected response shape: {detail}")
        self.method = method


class CodeforcesUnavailableError(CodeforcesError):
    """Codeforces could not be reached reliably; retries were exhausted."""

    def __init__(self, method: str, attempts: int, last_reason: str) -> None:
        super().__init__(f"{method}: unavailable after {attempts} attempt(s): {last_reason}")
        self.method = method
        self.attempts = attempts
        self.last_reason = last_reason


class RateLimiterTimeout(CodeforcesError):
    """Waiting for a rate-limiter slot would exceed the configured ``max_wait``."""

    def __init__(self, wait_seconds: float, max_wait: float) -> None:
        super().__init__(f"rate limiter wait {wait_seconds:.1f}s exceeds max_wait {max_wait:.1f}s")
        self.wait_seconds = wait_seconds
        self.max_wait = max_wait
