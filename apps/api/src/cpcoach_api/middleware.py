"""Pure-ASGI middleware: request context/access log, and a last-resort 500 handler.

Stack (outermost first): ``RequestContextMiddleware`` -> ``CORSMiddleware`` ->
``UnhandledErrorMiddleware`` -> FastAPI exception handlers -> routes. Keeping the 500 handler
inside CORS and the request context means even crash responses carry CORS headers and
``X-Request-ID`` (Starlette's own ServerErrorMiddleware sits outside every user middleware).
"""

from __future__ import annotations

import re
import time
import uuid

import structlog
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .errors import envelope_response

REQUEST_ID_HEADER = "X-Request-ID"
# Accept a caller's ID only if it is short and log-safe; otherwise generate one.
_VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")

logger = structlog.stdlib.get_logger("cpcoach_api.request")


def _incoming_request_id(scope: Scope) -> str | None:
    for name, value in scope.get("headers", []):
        if name == b"x-request-id":
            candidate = value.decode("latin-1").strip()
            return candidate if _VALID_REQUEST_ID.match(candidate) else None
    return None


def _xff_hops(scope: Scope) -> int:
    return sum(
        len([h for h in v.split(b",") if h.strip()])
        for k, v in scope.get("headers", [])
        if k == b"x-forwarded-for"
    )


class RequestContextMiddleware:
    """Sets ``X-Request-ID`` on every response, binds it to the log context, logs one line."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = _incoming_request_id(scope) or uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        status_code = 500
        start = time.perf_counter()

        async def send_with_id(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        with structlog.contextvars.bound_contextvars(request_id=request_id):
            try:
                await self.app(scope, receive, send_with_id)
            finally:
                logger.info(
                    "request",
                    method=scope["method"],
                    path=scope["path"],
                    status=status_code,
                    duration_ms=round((time.perf_counter() - start) * 1000, 1),
                    # Number of X-Forwarded-For entries (never the addresses): shows the proxy
                    # chain in front of the app, to check ratelimit.client_ip's assumptions.
                    xff_hops=_xff_hops(scope),
                )


class UnhandledErrorMiddleware:
    """Turns any uncaught exception into a 500 envelope (no stack trace in the response)."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started = False

        async def tracking_send(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, tracking_send)
        except Exception:
            logger.exception("unhandled exception", path=scope["path"])
            if started:  # headers already sent; nothing sensible left to do but close
                raise
            response = envelope_response(500, "internal_error", "Internal server error.")
            await response(scope, receive, send)
