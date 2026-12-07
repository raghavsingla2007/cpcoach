"""DATABASE_URL normalisation for asyncpg (Neon URLs carry libpq-only query params)."""

from __future__ import annotations

import pytest

from cpcoach_api.db.url import DatabaseURLError, normalize_database_url

NEON = (
    "postgresql://app:s3cret@ep-cool-name-123456.ap-southeast-1.aws.neon.tech/neondb"
    "?sslmode=require&channel_binding=require"
)


def test_neon_url_is_made_asyncpg_compatible() -> None:
    db = normalize_database_url(NEON)
    assert db.url.drivername == "postgresql+asyncpg"
    assert dict(db.url.query) == {}  # sslmode + channel_binding removed from the URL
    assert db.connect_args == {"ssl": "require"}
    assert (db.url.host, db.url.database, db.url.username) == (
        "ep-cool-name-123456.ap-southeast-1.aws.neon.tech",
        "neondb",
        "app",
    )
    assert db.url.password == "s3cret"


def test_redacted_hides_password() -> None:
    db = normalize_database_url(NEON)
    assert "s3cret" not in db.redacted()
    assert "s3cret" not in repr(db.url)


@pytest.mark.parametrize("scheme", ["postgres", "postgresql", "postgresql+asyncpg"])
def test_schemes_are_accepted(scheme: str) -> None:
    db = normalize_database_url(f"{scheme}://u:p@localhost:5432/db")
    assert db.url.drivername == "postgresql+asyncpg"


def test_remote_host_without_sslmode_still_requires_ssl() -> None:
    db = normalize_database_url("postgresql://u:p@db.example.com/db")
    assert db.connect_args == {"ssl": "require"}


@pytest.mark.parametrize("mode", ["prefer", "allow"])
def test_weak_remote_sslmode_is_upgraded(mode: str) -> None:
    db = normalize_database_url(f"postgresql://u:p@db.example.com/db?sslmode={mode}")
    assert db.connect_args == {"ssl": "require"}


def test_verify_full_is_kept() -> None:
    db = normalize_database_url("postgresql://u:p@db.example.com/db?sslmode=verify-full")
    assert db.connect_args == {"ssl": "verify-full"}


def test_remote_sslmode_disable_is_refused() -> None:
    with pytest.raises(DatabaseURLError, match="not allowed"):
        normalize_database_url("postgresql://u:p@db.example.com/db?sslmode=disable")


def test_local_postgres_has_no_ssl() -> None:
    db = normalize_database_url("postgresql+asyncpg://cpcoach:cpcoach@localhost:5432/cpcoach")
    assert db.connect_args == {}
    db = normalize_database_url("postgresql://u:p@127.0.0.1/db?sslmode=disable")
    assert db.connect_args == {}


def test_neon_pooler_disables_statement_cache() -> None:
    url = NEON.replace("ep-cool-name-123456", "ep-cool-name-123456-pooler")
    assert normalize_database_url(url).connect_args == {"ssl": "require", "statement_cache_size": 0}


def test_other_query_params_survive() -> None:
    url = "postgresql://u:p@localhost/db?options=x&command_timeout=10&gssencmode=disable"
    db = normalize_database_url(url)
    assert dict(db.url.query) == {"command_timeout": "10"}  # asyncpg kwargs only


def test_non_postgres_scheme_is_refused() -> None:
    with pytest.raises(DatabaseURLError, match="postgres URL"):
        normalize_database_url("mysql://u:p@localhost/db")


def test_garbage_url_error_does_not_echo_input() -> None:
    with pytest.raises(DatabaseURLError) as info:
        normalize_database_url("not a url with s3cret")
    assert "s3cret" not in str(info.value)
    assert info.value.__cause__ is None and info.value.__suppress_context__


def test_unknown_sslmode_is_refused() -> None:
    with pytest.raises(DatabaseURLError, match="unsupported sslmode"):
        normalize_database_url("postgresql://u:p@localhost/db?sslmode=bogus")
