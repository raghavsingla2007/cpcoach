"""Per-IP in-memory rate limits (PLAN.md §6, §9): 60 requests/min overall, 6 syncs/min.

No Redis: exactly one uvicorn worker runs, so a dict in this process is the whole picture (a
restart forgets the counters, which is fine for abuse control).

**Algorithm.** GCRA (the "generic cell rate algorithm", a token bucket stored as one float per
key): each key keeps a *theoretical arrival time* (TAT). A request at ``now`` is allowed if
``max(TAT, now) + interval - now <= period``, where ``interval = period / limit``; it then
advances TAT by ``interval``. This allows a burst of ``limit`` requests and then one every
``interval``, and the exact wait for a denied request is known (``Retry-After``). Keys whose TAT
is in the past are equivalent to absent and are swept, so memory is bounded by the number of IPs
seen within one period.

**Client IP behind Render's proxy.** The socket peer of the app on Render is Render's internal
proxy (a private address), so the client must come from ``X-Forwarded-For``. That header is
*client-controlled*: Render appends the address it saw to whatever the client sent (Render
community reports; Render does not document a guarantee). Taking the left-most entry would let
anyone pick a fresh IP per request and bypass every limit. Instead:

1. Trust ``X-Forwarded-For`` only if the socket peer itself is a trusted proxy (private,
   loopback or link-local address, or one of ``TRUSTED_PROXY_CIDRS``). A client connecting
   directly can never inject an IP.
2. Walk the header **right to left**, skipping trusted proxies; the first untrusted address is
   the client. Entries a client adds go to the *left* of what the proxies append, so they are
   never reached while a real address sits to their right.
3. IPv6 clients are keyed by their /64 (one subscriber usually owns a whole /64).

If a CDN in front of Render appended its own public address, every user behind one edge would
share a bucket; list the CDN's ranges in ``TRUSTED_PROXY_CIDRS`` then. The request log line
carries ``xff_hops`` (how many ``X-Forwarded-For`` entries arrived, never the IPs) so the proxy
chain can be checked in Render's logs without logging addresses.
"""

from __future__ import annotations

import ipaddress
import math
import re
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import structlog
from starlette.types import ASGIApp, Receive, Scope, Send

from .errors import envelope_response

IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network
IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address

logger = structlog.stdlib.get_logger(__name__)

_SYNC_PATH = re.compile(r"^/api/v1/handles/[^/]+/sync/?$")
_EXEMPT_PATHS = frozenset({"/api/v1/health"})  # Render health checks and uptime pings
_LIMITED_PREFIX = "/api/v1/"


# ----------------------------------------------------------------------------- GCRA
class RateLimiter:
    """``limit`` requests per ``period_s`` seconds per key (burst of ``limit``)."""

    def __init__(
        self,
        limit: int,
        period_s: float = 60.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        sweep_threshold: int = 1024,
    ) -> None:
        if limit < 1 or period_s <= 0:
            raise ValueError("limit must be >= 1 and period_s > 0")
        self.limit = limit
        self.period_s = period_s
        self._interval = period_s / limit
        self._clock = clock
        self._tat: dict[str, float] = {}
        self._sweep_at = sweep_threshold
        self._min_sweep = sweep_threshold

    def __len__(self) -> int:
        return len(self._tat)

    def hit(self, key: str) -> float:
        """Record a request; returns 0.0 if allowed, else the seconds until one would be."""
        now = self._clock()
        if len(self._tat) >= self._sweep_at:
            self._sweep(now)
        tat = max(self._tat.get(key, now), now)
        new_tat = tat + self._interval
        wait = new_tat - now - self.period_s
        if wait > 1e-9:
            return wait
        self._tat[key] = new_tat
        return 0.0

    def _sweep(self, now: float) -> None:
        self._tat = {k: t for k, t in self._tat.items() if t > now}
        self._sweep_at = max(self._min_sweep, 2 * len(self._tat))


# ----------------------------------------------------------------------------- client IP
DEFAULT_TRUSTED: tuple[IPNetwork, ...] = tuple(
    ipaddress.ip_network(n)
    for n in (
        "10.0.0.0/8",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "100.64.0.0/10",  # carrier-grade NAT / cloud internal
        "127.0.0.0/8",
        "169.254.0.0/16",
        "::1/128",
        "fc00::/7",
        "fe80::/10",
    )
)


def parse_networks(cidrs: Iterable[str]) -> tuple[IPNetwork, ...]:
    return tuple(ipaddress.ip_network(c.strip(), strict=False) for c in cidrs if c.strip())


def _parse_ip(value: str) -> IPAddress | None:
    value = value.strip().strip('"')
    if value.startswith("[") and "]" in value:  # "[v6]:port"
        value = value[1 : value.index("]")]
    elif value.count(":") == 1:  # "v4:port"
        value = value.split(":", 1)[0]
    try:
        ip = ipaddress.ip_address(value)
    except ValueError:
        return None
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    return ip


def _trusted(ip: IPAddress, trusted: Sequence[IPNetwork]) -> bool:
    return any(ip.version == net.version and ip in net for net in trusted)


def client_ip(
    peer: str | None, forwarded_for: Sequence[str], trusted: Sequence[IPNetwork]
) -> IPAddress | None:
    """The client address: see the module docstring. ``forwarded_for`` holds every
    ``X-Forwarded-For`` header value, in order."""
    peer_ip = _parse_ip(peer) if peer else None
    if peer_ip is None or not _trusted(peer_ip, trusted):
        return peer_ip
    hops = [h for value in forwarded_for for h in value.split(",") if h.strip()]
    for raw in reversed(hops):
        ip = _parse_ip(raw)
        if ip is None:  # garbage from a client: stop, everything further left is theirs too
            break
        if not _trusted(ip, trusted):
            return ip
    return peer_ip  # only trusted hops (internal traffic, or local dev)


def bucket_key(ip: IPAddress | None) -> str:
    if ip is None:
        return "unknown"
    if isinstance(ip, ipaddress.IPv6Address):
        return str(ipaddress.IPv6Network((ip, 64), strict=False))
    return str(ip)


# ----------------------------------------------------------------------------- middleware
@dataclass(frozen=True)
class RateLimitConfig:
    per_minute: int = 60
    sync_per_minute: int = 6
    trusted: tuple[IPNetwork, ...] = DEFAULT_TRUSTED


def forwarded_for_values(scope: Scope) -> list[str]:
    return [v.decode("latin-1") for k, v in scope.get("headers", []) if k == b"x-forwarded-for"]


class RateLimitMiddleware:
    """429 ``rate_limited`` + ``Retry-After`` once an IP exceeds a limit.

    Sits inside ``CORSMiddleware`` and ``RequestContextMiddleware`` so a 429 still carries the
    CORS headers (the browser can read it) and ``X-Request-ID``. CORS preflights (OPTIONS) and
    ``/health`` are not counted; neither is anything outside ``/api/v1/``.
    """

    def __init__(
        self,
        app: ASGIApp,
        config: RateLimitConfig,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.app = app
        self.config = config
        self.overall = RateLimiter(config.per_minute, 60.0, clock=clock)
        self.sync = RateLimiter(config.sync_per_minute, 60.0, clock=clock)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not self._counted(scope):
            await self.app(scope, receive, send)
            return

        peer = scope["client"][0] if scope.get("client") else None
        key = bucket_key(client_ip(peer, forwarded_for_values(scope), self.config.trusted))
        wait = self.overall.hit(key)
        bucket = "overall"
        if not wait and scope["method"] == "POST" and _SYNC_PATH.match(scope["path"]):
            wait = self.sync.hit(key)
            bucket = "sync"
        if wait:
            retry_after = max(1, math.ceil(wait))
            logger.warning("rate limited", bucket=bucket, retry_after=retry_after)
            what = "syncs" if bucket == "sync" else "requests"
            response = envelope_response(
                429,
                "rate_limited",
                f"Too many {what} from your network; try again in {retry_after} s.",
                headers={"Retry-After": str(retry_after)},
            )
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)

    @staticmethod
    def _counted(scope: Scope) -> bool:
        path: str = scope["path"]
        return (
            scope["method"] != "OPTIONS"
            and path.startswith(_LIMITED_PREFIX)
            and path.rstrip("/") not in _EXEMPT_PATHS
        )
