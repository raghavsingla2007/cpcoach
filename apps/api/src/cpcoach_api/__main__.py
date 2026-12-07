"""`python -m cpcoach_api [--reload]`: uvicorn, exactly one worker, host/port from settings."""

from __future__ import annotations

import sys

import uvicorn

from .config import get_settings
from .logging import configure_logging


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    uvicorn.run(
        "cpcoach_api.main:create_app",
        factory=True,
        host=settings.host,
        port=settings.port,
        workers=1,  # never more: the Codeforces limiter is per process
        reload="--reload" in sys.argv[1:],
        reload_dirs=["apps/api/src"] if "--reload" in sys.argv[1:] else None,
        log_config=None,  # keep our structlog handler
        access_log=False,  # RequestContextMiddleware logs one line per request
        # Off: uvicorn would rewrite the client address from X-Forwarded-For (left-most entry,
        # spoofable). ratelimit.client_ip derives it from the raw peer + header instead.
        proxy_headers=False,
    )


if __name__ == "__main__":
    main()
