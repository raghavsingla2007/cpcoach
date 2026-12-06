# cpcoach-cf-client

Typed async client for the [Codeforces API](https://codeforces.com/apiHelp), shared by the
CPCoach API (`apps/api`) and the training crawler (`ml/`).

- **Pydantic v2 models** for users, submissions, problems, contests and rating changes.
- **One rate limiter per process** (`AsyncRateLimiter`, default ≥ 2.1 s between calls), with an
  optional bounded wait that raises `RateLimiterTimeout` (the API maps it to `503 Retry-After`).
- **Retries with exponential backoff + jitter** on network errors, 5xx, non-JSON bodies and
  `Call limit exceeded`. `not found` raises `CodeforcesNotFoundError` without retrying.

```python
from cpcoach_cf_client import AsyncRateLimiter, CodeforcesClient

async with CodeforcesClient(limiter=AsyncRateLimiter(min_interval=2.1, max_wait=30)) as cf:
    subs = await cf.user_status("tourist", count=100)
```

All Codeforces access in this repo must go through this package (see `CLAUDE.md`).
