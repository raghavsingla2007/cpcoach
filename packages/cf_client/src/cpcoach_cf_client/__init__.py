"""Typed async Codeforces API client used by the CPCoach API and the training crawler."""

from .client import DEFAULT_BASE_URL, CodeforcesClient
from .errors import (
    CodeforcesAPIError,
    CodeforcesError,
    CodeforcesNotFoundError,
    CodeforcesSchemaError,
    CodeforcesUnavailableError,
    RateLimiterTimeout,
)
from .limiter import DEFAULT_MIN_INTERVAL_SECONDS, AsyncRateLimiter
from .models import (
    Contest,
    Member,
    Party,
    Problem,
    ProblemsetProblems,
    ProblemStatistics,
    RatingChange,
    Submission,
    User,
)

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MIN_INTERVAL_SECONDS",
    "AsyncRateLimiter",
    "CodeforcesAPIError",
    "CodeforcesClient",
    "CodeforcesError",
    "CodeforcesNotFoundError",
    "CodeforcesSchemaError",
    "CodeforcesUnavailableError",
    "Contest",
    "Member",
    "Party",
    "Problem",
    "ProblemStatistics",
    "ProblemsetProblems",
    "RateLimiterTimeout",
    "RatingChange",
    "Submission",
    "User",
]
