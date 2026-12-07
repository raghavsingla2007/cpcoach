"""FastAPI app factory. Run with exactly one worker (``python -m cpcoach_api`` / ``make api``):
the Codeforces rate limiter is per process."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager

import structlog
from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import __version__
from .config import Settings, get_settings
from .db.session import create_engine, create_session_factory
from .errors import register_error_handlers
from .logging import configure_logging
from .middleware import REQUEST_ID_HEADER, RequestContextMiddleware, UnhandledErrorMiddleware
from .routers import health

API_PREFIX = "/api/v1"

logger = structlog.stdlib.get_logger("cpcoach_api.main")


def _lifespan(settings: Settings) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # One engine per process; it connects lazily, so startup never waits for Neon.
        engine = None
        if settings.database_url is not None:
            engine = create_engine(settings.database_url.get_secret_value())
            app.state.db_sessions = create_session_factory(engine)
        else:
            logger.warning("DATABASE_URL is not set; database features are disabled")
            app.state.db_sessions = None
        app.state.db_engine = engine
        try:
            yield
        finally:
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
    app.include_router(v1)

    # add_middleware prepends: the last one added is the outermost.
    app.add_middleware(UnhandledErrorMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", REQUEST_ID_HEADER],
        expose_headers=[REQUEST_ID_HEADER],
        max_age=600,
    )
    app.add_middleware(RequestContextMiddleware)
    return app
