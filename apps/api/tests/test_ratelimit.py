"""Per-IP rate limits (ratelimit.py): GCRA maths, client-IP derivation, middleware contract."""

from __future__ import annotations

import ipaddress
from collections.abc import AsyncIterator, Callable

import httpx
import pytest
from fastapi import FastAPI

from cpcoach_api.config import Settings
from cpcoach_api.main import create_app
from cpcoach_api.ratelimit import (
    DEFAULT_TRUSTED,
    RateLimiter,
    bucket_key,
    client_ip,
    parse_networks,
)

ALLOWED = "http://localhost:3000"
RENDER_PROXY = "10.204.3.7"  # Render's internal proxy: a private address


class FakeClock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


# ----------------------------------------------------------------------------- GCRA
def test_burst_then_steady_rate() -> None:
    clock = FakeClock()
    rl = RateLimiter(60, 60.0, clock=clock)
    assert all(rl.hit("a") == 0.0 for _ in range(60))  # burst of 60
    assert rl.hit("a") == pytest.approx(1.0)  # 61st: one slot frees up every second
    clock.t += 0.5
    assert rl.hit("a") == pytest.approx(0.5)
    clock.t += 0.5
    assert rl.hit("a") == 0.0
    assert rl.hit("a") == pytest.approx(1.0)


def test_denied_requests_do_not_extend_the_wait() -> None:
    clock = FakeClock()
    rl = RateLimiter(6, 60.0, clock=clock)
    for _ in range(6):
        rl.hit("a")
    waits = [rl.hit("a") for _ in range(20)]
    assert waits == [pytest.approx(10.0)] * 20


def test_keys_are_independent_and_recover_fully() -> None:
    clock = FakeClock()
    rl = RateLimiter(2, 60.0, clock=clock)
    rl.hit("a"), rl.hit("a")
    assert rl.hit("a") > 0
    assert rl.hit("b") == 0.0
    clock.t += 60
    assert [rl.hit("a"), rl.hit("a"), rl.hit("a") > 0] == [0.0, 0.0, True]


def test_expired_keys_are_swept() -> None:
    clock = FakeClock()
    rl = RateLimiter(10, 60.0, clock=clock, sweep_threshold=100)
    for i in range(100):
        rl.hit(f"ip{i}")
    assert len(rl) == 100
    clock.t += 61  # every TAT is now in the past
    rl.hit("new")
    assert len(rl) == 1


def test_invalid_limits_rejected() -> None:
    with pytest.raises(ValueError):
        RateLimiter(0)


# ----------------------------------------------------------------------------- client IP
def ip(s: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    return ipaddress.ip_address(s)


@pytest.mark.parametrize(
    ("peer", "xff", "expected"),
    [
        # Direct connection from the internet: the header is ignored (cannot be spoofed).
        ("203.0.113.9", ["1.2.3.4"], "203.0.113.9"),
        # Behind Render: the proxy appended the address it saw.
        (RENDER_PROXY, ["198.51.100.7"], "198.51.100.7"),
        # A client-supplied header is prepended to (left of) the real address: ignored.
        (RENDER_PROXY, ["1.2.3.4, 9.9.9.9, 198.51.100.7"], "198.51.100.7"),
        (RENDER_PROXY, ["1.2.3.4", "198.51.100.7"], "198.51.100.7"),  # repeated header
        # A client claiming a private address does not become "trusted".
        (RENDER_PROXY, ["10.0.0.1, 198.51.100.7"], "198.51.100.7"),
        # Internal hops to the right are skipped.
        (RENDER_PROXY, ["198.51.100.7, 10.1.1.1, 172.16.0.3"], "198.51.100.7"),
        # Ports and IPv6 forms.
        (RENDER_PROXY, ["198.51.100.7:4711"], "198.51.100.7"),
        (RENDER_PROXY, ["[2001:db8::1]:443"], "2001:db8::1"),
        (RENDER_PROXY, ["2001:db8::1"], "2001:db8::1"),
        (RENDER_PROXY, ["::ffff:198.51.100.7"], "198.51.100.7"),
        # No header / only internal hops / garbage: fall back to the peer.
        (RENDER_PROXY, [], RENDER_PROXY),
        (RENDER_PROXY, ["10.0.0.5"], RENDER_PROXY),
        (RENDER_PROXY, ["not-an-ip"], RENDER_PROXY),
        ("127.0.0.1", [], "127.0.0.1"),
    ],
)
def test_client_ip(peer: str, xff: list[str], expected: str) -> None:
    assert client_ip(peer, xff, DEFAULT_TRUSTED) == ip(expected)


def test_garbage_stops_the_walk() -> None:
    # Everything left of a malformed entry was written by the client.
    assert client_ip(RENDER_PROXY, ["5.5.5.5, junk, 10.0.0.2"], DEFAULT_TRUSTED) == ip(RENDER_PROXY)


def test_extra_trusted_cidrs_skip_a_cdn_hop() -> None:
    cdn = "104.16.0.10"
    xff = [f"198.51.100.7, {cdn}"]
    assert client_ip(RENDER_PROXY, xff, DEFAULT_TRUSTED) == ip(cdn)
    trusted = DEFAULT_TRUSTED + parse_networks(["104.16.0.0/13"])
    assert client_ip(RENDER_PROXY, xff, trusted) == ip("198.51.100.7")


def test_no_peer() -> None:
    assert client_ip(None, ["1.2.3.4"], DEFAULT_TRUSTED) is None
    assert bucket_key(None) == "unknown"


def test_ipv6_clients_share_a_64() -> None:
    assert bucket_key(ip("2001:db8:1:2:aaaa::1")) == bucket_key(ip("2001:db8:1:2:bbbb::9"))
    assert bucket_key(ip("2001:db8:1:2::1")) != bucket_key(ip("2001:db8:1:3::1"))
    assert bucket_key(ip("198.51.100.7")) == "198.51.100.7"


# ----------------------------------------------------------------------------- middleware
ClientFactory = Callable[..., httpx.AsyncClient]


@pytest.fixture
async def limited_app(settings: Settings) -> AsyncIterator[FastAPI]:
    app = create_app(settings)  # no DB: sync answers 503, which still counts
    async with app.router.lifespan_context(app):
        yield app


@pytest.fixture
def make_client(limited_app: FastAPI) -> ClientFactory:
    def make(peer: str = RENDER_PROXY) -> httpx.AsyncClient:
        transport = httpx.ASGITransport(
            app=limited_app, raise_app_exceptions=False, client=(peer, 50000)
        )
        return httpx.AsyncClient(transport=transport, base_url="http://test")

    return make


def from_ip(addr: str) -> dict[str, str]:
    return {"X-Forwarded-For": addr, "Origin": ALLOWED}


async def test_61st_request_in_a_minute_is_429(make_client: ClientFactory) -> None:
    async with make_client() as c:
        for _ in range(60):
            r = await c.get("/api/v1/nope", headers=from_ip("198.51.100.7"))
            assert r.status_code == 404  # counted, whatever the outcome
        r = await c.get("/api/v1/nope", headers=from_ip("198.51.100.7"))
    assert r.status_code == 429
    assert r.json() == {
        "error": {
            "code": "rate_limited",
            "message": "Too many requests from your network; try again in 1 s.",
        }
    }
    assert r.headers["retry-after"] == "1"
    # The browser can read it: CORS headers and the request id are still there.
    assert r.headers["access-control-allow-origin"] == ALLOWED
    assert "retry-after" in r.headers["access-control-expose-headers"].lower()
    assert "x-request-id" in r.headers


async def test_7th_sync_in_a_minute_is_429(make_client: ClientFactory) -> None:
    async with make_client() as c:
        for i in range(6):
            r = await c.post(f"/api/v1/handles/user{i}/sync", headers=from_ip("198.51.100.7"))
            assert r.status_code == 503  # no DB here; the limit is what's being tested
        r = await c.post("/api/v1/handles/other/sync", headers=from_ip("198.51.100.7"))
        assert r.status_code == 429
        assert r.json()["error"]["message"].startswith("Too many syncs")
        assert 1 <= int(r.headers["retry-after"]) <= 10
        # Reads are still allowed (separate, larger budget).
        ok = await c.get("/api/v1/handles/other", headers=from_ip("198.51.100.7"))
        assert ok.status_code == 503


async def test_limits_are_per_client_ip(make_client: ClientFactory) -> None:
    async with make_client() as c:
        for _ in range(6):
            await c.post("/api/v1/handles/tourist/sync", headers=from_ip("198.51.100.7"))
        blocked = await c.post("/api/v1/handles/tourist/sync", headers=from_ip("198.51.100.7"))
        other = await c.post("/api/v1/handles/tourist/sync", headers=from_ip("198.51.100.8"))
    assert (blocked.status_code, other.status_code) == (429, 503)


async def test_spoofed_forwarded_for_does_not_reset_the_limit(make_client: ClientFactory) -> None:
    async with make_client() as c:
        statuses = [
            # A new fake left-most IP each time; Render appends the real one on the right.
            (
                await c.post(
                    "/api/v1/handles/tourist/sync",
                    headers=from_ip(f"1.2.3.{i}, 198.51.100.7"),
                )
            ).status_code
            for i in range(8)
        ]
    assert statuses == [503] * 6 + [429] * 2


async def test_direct_clients_cannot_choose_their_ip(make_client: ClientFactory) -> None:
    async with make_client(peer="203.0.113.9") as c:
        statuses = [
            (
                await c.post("/api/v1/handles/tourist/sync", headers=from_ip(f"1.2.3.{i}"))
            ).status_code
            for i in range(7)
        ]
    assert statuses[-1] == 429


async def test_health_and_preflight_are_not_counted(make_client: ClientFactory) -> None:
    async with make_client() as c:
        for _ in range(70):
            assert (
                await c.get("/api/v1/health", headers=from_ip("198.51.100.7"))
            ).status_code == 200
            pre = await c.options(
                "/api/v1/handles/tourist/sync",
                headers={**from_ip("198.51.100.7"), "Access-Control-Request-Method": "POST"},
            )
            assert pre.status_code == 200
        r = await c.get("/api/v1/nope", headers=from_ip("198.51.100.7"))
    assert r.status_code == 404  # still has its whole budget


async def test_rate_limit_can_be_disabled(settings: Settings) -> None:
    app = create_app(settings.model_copy(update={"rate_limit_enabled": False}))
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app, client=(RENDER_PROXY, 1))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            codes = {(await c.post("/api/v1/handles/tourist/sync")).status_code for _ in range(10)}
    assert codes == {503}


def test_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRUSTED_PROXY_CIDRS", "104.16.0.0/13, 2400:cb00::/32")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "120")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.trusted_proxy_cidrs == ["104.16.0.0/13", "2400:cb00::/32"]
    assert (s.rate_limit_per_minute, s.sync_rate_limit_per_minute) == (120, 6)
    monkeypatch.setenv("TRUSTED_PROXY_CIDRS", "not-a-cidr")
    with pytest.raises(ValueError):
        Settings(_env_file=None)  # type: ignore[call-arg]
