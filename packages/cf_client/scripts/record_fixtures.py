"""Record real Codeforces API responses as small, trimmed test fixtures.

Run ONCE by hand (it hits the real API; tests never do):

    uv run --package cpcoach-cf-client python packages/cf_client/scripts/record_fixtures.py

Every request goes through ``CodeforcesClient`` and its ``AsyncRateLimiter`` (>= 2.1 s apart), so
the recorder obeys the same rate limit as production. Raw response bodies are captured with an
httpx response hook, then trimmed deterministically to small representative samples and written
to ``packages/cf_client/tests/fixtures/cf/`` together with ``manifest.json``, which records the
request params, HTTP status and trimming applied to each file.

Codeforces almost never returns an in-queue submission (no ``verdict``) on demand, so one is
hand-crafted from the newest recorded submission; the manifest flags it as ``handcrafted``.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import logging
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from cpcoach_cf_client import AsyncRateLimiter, CodeforcesClient, CodeforcesNotFoundError
from cpcoach_cf_client.client import DEFAULT_TIMEOUT_SECONDS, DEFAULT_USER_AGENT

logger = logging.getLogger("record_fixtures")

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "cf"
Json = Any


class Recorder:
    """httpx response hook that keeps the last raw body and status per API method."""

    def __init__(self) -> None:
        self.raw: dict[str, tuple[int, dict[str, str], Json]] = {}

    async def __call__(self, response: httpx.Response) -> None:
        await response.aread()
        method = response.url.path.rsplit("/", 1)[-1]
        self.raw[method] = (response.status_code, dict(response.url.params), response.json())


def _ok(result: Json) -> Json:
    return {"status": "OK", "result": result}


# ----------------------------------------------------------------------------- trimming
def trim_user_status(subs: list[Json], limit: int) -> list[Json]:
    """Keep a diverse sample: one submission per (participantType, verdict, rated?, gym?)."""
    seen: set[tuple[str, str, bool, bool]] = set()
    kept: list[Json] = []
    for sub in subs:
        key = (
            sub["author"]["participantType"],
            sub.get("verdict", ""),
            "rating" in sub["problem"],
            sub.get("contestId", 0) >= 100_000,
        )
        if key not in seen:
            seen.add(key)
            kept.append(sub)
        if len(kept) >= limit:
            break
    return kept  # still newest first, as Codeforces returns them


def add_in_queue_submission(subs: list[Json]) -> list[Json]:
    """Prepend a hand-crafted, still-judging copy of the newest submission (no verdict)."""
    newest = subs[0]
    pending = copy.deepcopy(newest)
    pending["id"] = max(s["id"] for s in subs) + 1
    pending["creationTimeSeconds"] = newest["creationTimeSeconds"] + 60
    pending["relativeTimeSeconds"] = newest["relativeTimeSeconds"] + 60
    for key in ("verdict", "points"):
        pending.pop(key, None)
    pending.update(passedTestCount=0, timeConsumedMillis=0, memoryConsumedBytes=0)
    return [pending, *subs]


def trim_problemset(result: Json, limit: int) -> Json:
    """Keep problems covering edge cases (unrated, no tags, points, sub-indices) + their stats."""
    problems: list[Json] = result["problems"]
    picks: list[Json] = []

    def take(pred: Any, n: int = 1) -> None:
        for p in problems:
            if n == 0 or len(picks) >= limit:
                return
            if p not in picks and pred(p):
                picks.append(p)
                n -= 1

    take(lambda p: True, 4)  # newest problems
    take(lambda p: "rating" not in p)
    take(lambda p: not p.get("tags"))
    take(lambda p: "points" in p)
    take(lambda p: any(c.isdigit() for c in p["index"]))  # e.g. "E1"/"E2"
    take(lambda p: "*special" in p.get("tags", []))
    take(lambda p: p.get("rating", 0) >= 3000)
    take(lambda p: p.get("rating") == 800)
    take(lambda p: True, limit)  # fill up with the next newest

    keys = {(p.get("contestId"), p["index"]) for p in picks}
    stats = [s for s in result["problemStatistics"] if (s.get("contestId"), s["index"]) in keys]
    return {"problems": picks, "problemStatistics": stats}


def trim_contest_list(contests: list[Json], must_include: int, limit: int) -> list[Json]:
    """Keep upcoming contests, one finished contest per type, and the ratingChanges contest."""
    picks: list[Json] = [c for c in contests if c["phase"] == "BEFORE"][:3]
    for ctype in ("CF", "ICPC", "IOI"):
        picks += [c for c in contests if c["phase"] == "FINISHED" and c["type"] == ctype][:1]
    picks += [c for c in contests if c["id"] == must_include and c not in picks]
    picks += [c for c in contests if c["phase"] not in ("BEFORE", "FINISHED")][:1]
    unique = {c["id"]: c for c in picks}
    order = {c["id"]: i for i, c in enumerate(contests)}
    return sorted(unique.values(), key=lambda c: order[c["id"]])[:limit]


def trim_rating_changes(changes: list[Json], handle: str, limit: int) -> list[Json]:
    """Keep ranks spread evenly over the standings (first and last included) + ``handle``."""
    n = len(changes)
    idx = {round(i * (n - 1) / (limit - 1)) for i in range(limit)} if n > limit else set(range(n))
    idx |= {i for i, c in enumerate(changes) if c["handle"].lower() == handle.lower()}
    return [changes[i] for i in sorted(idx)]


# ----------------------------------------------------------------------------- main
@dataclass(frozen=True)
class Fixture:
    name: str
    method: str
    http_status: int
    params: dict[str, str]
    raw_result_len: int | None
    body: Json
    trim: str
    handcrafted: str | None = None


async def fetch(handle: str, contest_id: int | None, status_count: int) -> list[Fixture]:
    """Call the real API through our client + limiter and return trimmed fixtures (no disk I/O)."""
    recorder = Recorder()
    http = httpx.AsyncClient(
        timeout=DEFAULT_TIMEOUT_SECONDS,
        headers={"User-Agent": DEFAULT_USER_AGENT, "Accept": "application/json"},
        event_hooks={"response": [recorder]},
    )
    fixtures: list[Fixture] = []

    def keep(name: str, method: str, trim: str, body: Json = None, **extra: str) -> Json:
        status, params, raw = recorder.raw[method]
        raw_result = raw.get("result")
        fixtures.append(
            Fixture(
                name=name,
                method=method,
                http_status=status,
                params=params,
                raw_result_len=len(raw_result) if isinstance(raw_result, list) else None,
                body=raw if body is None else body,
                trim=trim,
                **extra,
            )
        )
        return raw

    def raw_result(method: str) -> Json:
        return recorder.raw[method][2]["result"]

    async with CodeforcesClient(limiter=AsyncRateLimiter(), http_client=http) as cf:
        await cf.user_info([handle])
        keep("user.info.json", "user.info", "none")

        await cf.user_status(handle, from_=1, count=status_count)
        subs = trim_user_status(raw_result("user.status"), limit=14)
        keep(
            "user.status.json",
            "user.status",
            "one submission per (participantType, verdict, rated, gym); max 14",
            _ok(add_in_queue_submission(subs)),
            handcrafted="result[0]: in-queue copy of result[1] (no verdict, zeroed resources)",
        )

        rating = await cf.user_rating(handle)
        keep(
            "user.rating.json",
            "user.rating",
            "first 8 (contiguous)",
            _ok(raw_result("user.rating")[:8]),
        )

        await cf.problemset_problems()
        keep(
            "problemset.problems.json",
            "problemset.problems",
            "edge-case problems (unrated, untagged, points, sub-index) + matching statistics",
            _ok(trim_problemset(raw_result("problemset.problems"), limit=14)),
        )

        cid = contest_id if contest_id is not None else rating[-1].contest_id
        await cf.contest_rating_changes(cid)
        keep(
            "contest.ratingChanges.json",
            "contest.ratingChanges",
            f"20 ranks spread evenly over the standings + {handle}",
            _ok(trim_rating_changes(raw_result("contest.ratingChanges"), handle, limit=20)),
        )

        await cf.contest_list(gym=False)
        keep(
            "contest.list.json",
            "contest.list",
            "upcoming, one finished per type, running (if any), and the ratingChanges contest",
            _ok(trim_contest_list(raw_result("contest.list"), cid, limit=10)),
        )

        missing = f"no_such_user_{uuid.uuid4().hex[:10]}"
        try:
            await cf.user_info([missing])
        except CodeforcesNotFoundError:
            pass
        else:
            raise RuntimeError(f"expected {missing!r} not to exist")
        keep("user.info.not_found.json", "user.info", "none")

    return fixtures


def write(out: Path, fixtures: list[Fixture]) -> None:
    """Write each fixture body plus ``manifest.json`` describing how it was recorded."""
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, Json] = {}
    for fx in fixtures:
        path = out / fx.name
        path.write_text(json.dumps(fx.body, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        meta = {k: v for k, v in asdict(fx).items() if k not in ("name", "body")}
        files[fx.name] = {k: v for k, v in meta.items() if v is not None or k != "handcrafted"}
        logger.info("wrote %s (%d bytes)", path.name, path.stat().st_size)
    manifest = {
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "recorder": "packages/cf_client/scripts/record_fixtures.py",
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    total = sum(p.stat().st_size for p in out.glob("*.json"))
    logger.info("done: %d bytes in %s", total, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--handle", default="tourist", help="a public, active, rated handle")
    parser.add_argument(
        "--contest-id", type=int, default=None, help="default: the handle's latest rated contest"
    )
    parser.add_argument("--status-count", type=int, default=500)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    write(args.out, asyncio.run(fetch(args.handle, args.contest_id, args.status_count)))


if __name__ == "__main__":
    main()
