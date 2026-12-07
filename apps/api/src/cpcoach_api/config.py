"""Settings from environment variables (and a local ``.env``), via pydantic-settings.

Every setting here is listed in ``.env.example``.
"""

from __future__ import annotations

import ipaddress
import re
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

_ORIGIN = re.compile(
    r"^(?P<scheme>https?)://(?P<host>[A-Za-z0-9.-]+|\[[0-9a-fA-F:]+\])(:\d{1,5})?$"
)
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]"}
# apps/api/models when running from the repository (the image sets MODEL_DIR=/app/models).
DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "models"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", populate_by_name=True
    )

    # --- server
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)  # Render injects PORT
    # GIT_SHA wins if set; on Render it falls back to RENDER_GIT_COMMIT (set at runtime).
    git_sha: str = Field(
        default="dev", validation_alias=AliasChoices("GIT_SHA", "RENDER_GIT_COMMIT")
    )

    # --- logging
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["console", "json"] = "console"

    # --- CORS: comma-separated strict allowlist of exact origins (no wildcard)
    cors_origins: Annotated[list[str], NoDecode] = ["http://localhost:3000"]

    # --- per-IP rate limits (ratelimit.py): in memory, one process
    rate_limit_enabled: bool = True
    rate_limit_per_minute: int = Field(default=60, ge=1)
    sync_rate_limit_per_minute: int = Field(default=6, ge=1)
    # Extra proxy ranges (CIDR, comma-separated) whose X-Forwarded-For entries are skipped when
    # finding the client IP. Private/loopback/link-local ranges are always trusted.
    trusted_proxy_cidrs: Annotated[list[str], NoDecode] = []

    # --- database (used from roadmap task 10; never logged)
    database_url: SecretStr | None = None

    # --- Codeforces client: one client + limiter per process (services/codeforces.py)
    cf_api_base_url: str = "https://codeforces.com/api"
    cf_min_interval_seconds: float = Field(default=2.1, ge=2.1)
    # A request that would wait longer than this for a limiter slot gets 503 + Retry-After.
    cf_max_wait_seconds: float = Field(default=30.0, gt=0)
    # Large user.status bodies are several MB (PLAN.md §4: 60 s read timeout).
    cf_timeout_seconds: float = Field(default=60.0, gt=0)

    # --- handle sync (POST /handles/{h}/sync)
    # A sync within this many seconds of the last one returns stored data (no CF calls).
    sync_debounce_seconds: float = Field(default=300.0, ge=0)
    # GET /handles/{h} reports stale=true past this age; the web app then calls /sync.
    handle_stale_seconds: float = Field(default=3600.0, gt=0)
    # Incremental syncs page user.status by this many submissions...
    sync_page_size: int = Field(default=200, ge=10, le=10000)
    # ...for at most this many pages, then fetch the full history in one call instead.
    sync_max_incremental_pages: int = Field(default=5, ge=1)

    # --- catalog (problemset.problems + contest.list), refreshed when older than this
    catalog_max_age_hours: float = Field(default=24.0, gt=0)
    # Check (and refresh if stale) in the background when the API starts.
    catalog_sync_on_startup: bool = True

    # --- nightly job (``python -m cpcoach_api.jobs.nightly``, .github/workflows/nightly.yml)
    # Handles viewed (GET /handles/{h}) within this many days are re-synced...
    nightly_window_days: int = Field(default=7, ge=1)
    # ...at most this many, most recently viewed first...
    nightly_max_handles: int = Field(default=300, ge=0)
    # ...within this wall-clock budget (the rest are skipped and logged).
    nightly_time_budget_seconds: float = Field(default=2400.0, gt=0)
    # Public API base URL whose /api/v1/health the job pings last (unset: no ping).
    api_base_url: str | None = None

    # --- model bundle (PLAN.md §5.7): loaded once at startup; a bad bundle stops the API
    model_dir: Path = DEFAULT_MODEL_DIR

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_level(cls, value: object) -> object:
        return value.upper() if isinstance(value, str) else value

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        if isinstance(value, str):
            value = [o.strip() for o in value.split(",")]
        if isinstance(value, list):
            origins = [str(o).strip().rstrip("/") for o in value if str(o).strip()]
            if any("*" in o for o in origins):
                raise ValueError("CORS_ORIGINS must list exact origins; wildcards are not allowed")
            for origin in origins:
                m = _ORIGIN.match(origin)
                if m is None:
                    raise ValueError(f"CORS origin {origin!r} must be scheme://host[:port]")
                if m["scheme"] == "http" and m["host"] not in _LOCAL_HOSTS:
                    raise ValueError(f"CORS origin {origin!r} must use https (except localhost)")
            return origins
        return value

    @field_validator("trusted_proxy_cidrs", mode="before")
    @classmethod
    def _split_cidrs(cls, value: object) -> object:
        if isinstance(value, str):
            value = [c.strip() for c in value.split(",") if c.strip()]
        if isinstance(value, list):
            for cidr in value:
                ipaddress.ip_network(str(cidr).strip(), strict=False)  # ValueError if invalid
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
