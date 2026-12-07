"""FastAPI app factory. Run with exactly one worker (``python -m cpcoach_api`` / ``make api``):
the Codeforces rate limiter is per process."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import timedelta

import structlog
from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import __version__
from .config import Settings, get_settings
from .db.session import create_engine, create_session_factory
from .errors import register_error_handlers
from .logging import configure_logging
from .middleware import REQUEST_ID_HEADER, RequestContextMiddleware, UnhandledErrorMiddleware
from .ml_runtime.model import load_model
from .ratelimit import DEFAULT_TRUSTED, RateLimitConfig, RateLimitMiddleware, parse_networks
from .routers import analytics, contests, handles, health, model, recommendations
from .services.analytics import AnalyticsService
from .services.catalog import refresh_catalog_in_background
from .services.codeforces import CodeforcesGateway
from .services.contests import ContestService
from .services.recommender import RecommenderService
from .services.sync import HandleSyncService, SyncPolicy

API_PREFIX = "/api/v1"

logger = structlog.stdlib.get_logger("cpcoach_api.main")


def _lifespan(settings: Settings) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # The model bundle first: a bundle that fails its sha256 / feature-spec checks stops the
        # process here (fail fast) instead of serving a mismatched model.
        app.state.model = load_model(settings.model_dir)
        # One engine per process; it connects lazily, so startup never waits for Neon.
        engine = None
        if settings.database_url is not None:
            engine = create_engine(settings.database_url.get_secret_value())
            app.state.db_sessions = create_session_factory(engine)
        else:
            logger.warning("DATABASE_URL is not set; database features are disabled")
            app.state.db_sessions = None
        app.state.db_engine = engine
        # The process's only Codeforces client/limiter (1 uvicorn worker => global limiter).
        cf = CodeforcesGateway.from_settings(settings)
        app.state.cf = cf

        app.state.recommender = (
            RecommenderService(app.state.db_sessions, app.state.model)
            if app.state.db_sessions is not None
            else None
        )
        app.state.sync = (
            HandleSyncService(
                app.state.db_sessions,
                cf,
                policy=SyncPolicy(
                    debounce=timedelta(seconds=settings.sync_debounce_seconds),
                    page_size=settings.sync_page_size,
                    max_incremental_pages=settings.sync_max_incremental_pages,
                ),
                on_synced=app.state.recommender.on_synced,
            )
            if app.state.db_sessions is not None
            else None
        )

        app.state.contests = (
            ContestService(app.state.db_sessions, cf) if app.state.db_sessions is not None else None
        )
        app.state.analytics = (
            AnalyticsService(app.state.db_sessions, expected=app.state.recommender.expected_rates)
            if app.state.db_sessions is not None
            else None
        )

        catalog_task: asyncio.Task[None] | None = None
        if app.state.db_sessions is not None and settings.catalog_sync_on_startup:
            catalog_task = asyncio.create_task(
                refresh_catalog_in_background(
                    app.state.db_sessions,
                    cf,
                    max_age=timedelta(hours=settings.catalog_max_age_hours),
                ),
                name="catalog-refresh",
            )
        app.state.catalog_task = catalog_task
        try:
            yield
        finally:
            if catalog_task is not None and not catalog_task.done():
                catalog_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await catalog_task
            await cf.aclose()
            if engine is not None:
                await engine.dispose()

    return lifespan


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_format)

    app = FastAPI(title="CPCoach API", version=__version__, lifespan=_lifespan(settings))
    app.dependency_overrides[get_settings] = lambda: settings
    register_error_handlers(app)

    v1 = APIRouter(prefix=API_PREFIX)
    v1.include_router(health.router)
    v1.include_router(handles.router)
    v1.include_router(analytics.router)
    v1.include_router(recommendations.router)
    v1.include_router(model.router)
    v1.include_router(contests.router)
    app.include_router(v1)

    # add_middleware prepends: the last one added is the outermost. Order (outermost first):
    # RequestContext -> CORS -> RateLimit -> UnhandledError -> routes, so a 429 carries CORS
    # headers and X-Request-ID, and CORS preflights never count against the limits.
    app.add_middleware(UnhandledErrorMiddleware)
    if settings.rate_limit_enabled:
        app.add_middleware(
            RateLimitMiddleware,
            config=RateLimitConfig(
                per_minute=settings.rate_limit_per_minute,
                sync_per_minute=settings.sync_rate_limit_per_minute,
                trusted=DEFAULT_TRUSTED + parse_networks(settings.trusted_proxy_cidrs),
            ),
        )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", REQUEST_ID_HEADER],
        # Retry-After is not CORS-safelisted: expose it so the web app can honour 429/503.
        expose_headers=[REQUEST_ID_HEADER, "Retry-After"],
        max_age=600,
    )
    app.add_middleware(RequestContextMiddleware)
    return app
