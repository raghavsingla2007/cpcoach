"""Normalise ``DATABASE_URL`` for SQLAlchemy + asyncpg (used by the app *and* Alembic).

Neon hands out libpq-style URLs such as
``postgresql://user:pw@ep-x.region.aws.neon.tech/db?sslmode=require&channel_binding=require``.
asyncpg rejects libpq-only query parameters, so:

* the scheme becomes ``postgresql+asyncpg`` (``postgres://`` and ``postgresql://`` accepted);
* ``sslmode`` (or ``ssl``) moves to asyncpg's ``ssl=`` connect argument; libpq-only parameters
  (``channel_binding``, ``sslrootcert``...) are dropped;
* SSL is **required** for every non-local host even when the URL does not ask for it, so a
  production URL can never silently connect in plain text; ``sslmode=disable`` is refused for
  non-local hosts;
* Neon's pooled endpoint (``-pooler`` in the host) gets ``statement_cache_size=0`` (PgBouncer in
  transaction mode cannot use prepared statements).

The URL contains a password: never log it. ``redacted()`` is safe to log.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.engine import URL, make_url

_ASYNC_DRIVER = "postgresql+asyncpg"
_ACCEPTED_SCHEMES = {"postgres", "postgresql", "postgresql+asyncpg"}
# libpq connection parameters asyncpg does not understand (dropped from the query string).
_LIBPQ_ONLY = {
    "channel_binding",
    "sslrootcert",
    "sslcert",
    "sslkey",
    "sslcrl",
    "sslpassword",
    "sslnegotiation",
    "gssencmode",
    "target_session_attrs",
    "connect_timeout",
    "application_name",
    "options",
}
_SSL_MODES = {"disable", "allow", "prefer", "require", "verify-ca", "verify-full"}
_WEAK_SSL_MODES = (None, "disable", "allow", "prefer")
_LOCAL_HOSTS = {None, "", "localhost", "127.0.0.1", "::1", "postgres"}


class DatabaseURLError(ValueError):
    """DATABASE_URL cannot be used safely (the message never contains the URL)."""


@dataclass(frozen=True)
class DatabaseURL:
    url: URL
    connect_args: dict[str, Any] = field(default_factory=dict)

    def redacted(self) -> str:
        return self.url.render_as_string(hide_password=True)


def is_local_host(host: str | None) -> bool:
    return host in _LOCAL_HOSTS


def normalize_database_url(raw: str) -> DatabaseURL:
    try:
        url = make_url(raw.strip())
    except Exception:  # sqlalchemy's message quotes the URL: never chain or echo it
        raise DatabaseURLError("DATABASE_URL is not a valid database URL") from None
    if url.drivername not in _ACCEPTED_SCHEMES:
        raise DatabaseURLError(
            f"DATABASE_URL must be a postgres URL (got scheme {url.drivername!r})"
        )

    query: dict[str, Any] = dict(url.query)
    sslmode = query.pop("sslmode", None)
    ssl_alias = query.pop("ssl", None)
    sslmode = sslmode or ssl_alias
    if isinstance(sslmode, tuple):
        sslmode = sslmode[-1]
    for key in _LIBPQ_ONLY:
        query.pop(key, None)

    if sslmode is not None and sslmode not in _SSL_MODES:
        raise DatabaseURLError(f"unsupported sslmode {sslmode!r}")
    if not is_local_host(url.host) and sslmode in _WEAK_SSL_MODES:
        if sslmode == "disable":
            raise DatabaseURLError("sslmode=disable is not allowed for a remote database")
        sslmode = "require"

    connect_args: dict[str, Any] = {}
    if sslmode is not None and sslmode != "disable":
        connect_args["ssl"] = sslmode
    if url.host and "-pooler" in url.host:
        connect_args["statement_cache_size"] = 0

    return DatabaseURL(
        url=url.set(drivername=_ASYNC_DRIVER, query=query), connect_args=connect_args
    )
