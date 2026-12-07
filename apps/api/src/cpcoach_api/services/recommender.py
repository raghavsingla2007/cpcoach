"""Skills, daily recommendations and the model card (PLAN.md §1 flow 3, §5.6, §5.7, §6).

**Catalog cache.** The point-in-time code needs the whole problem catalog as numpy arrays. It is
built once per process from Postgres (``repositories.history.load_problem_records``, the same
records the parity test checks) and rebuilt only when the catalog changes (problem count or
``updated_at``). Popularity is the bundle's ``problem_stats.npz``, frozen at the crawl date.

**Recommendations** for (handle, UTC date, served strategy, model version):

1. a stored active list is returned as is (``cached: true``);
2. otherwise, off the event loop (``run_in_threadpool``): ``build_user_state`` as of now,
   ``generate_candidates``, ``build_features``, then ``LightGBM.predict`` (``ltr``) or the B2
   heuristic (``baseline``), the top 10, and ``core.reasons``; the list is stored.

**Fallbacks** (PLAN.md §5.6-§5.7): ``strategy=ltr`` is served as ``baseline`` with
``fallback_reason="gate_failed"`` when the bundle has no usable ranker, and with
``"cold_start"`` for handles with < 30 submissions or no practice/virtual/upsolve attempts.

**After a sync** (``on_synced``): skills are refit and stored, ``solved_at`` is set on earlier
recommended items the handle has since solved (online hit rate), and today's lists are
superseded so the next request regenerates them.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import structlog
from starlette.concurrency import run_in_threadpool

from cpcoach_core.attempts import SubmissionRecord
from cpcoach_core.baselines import b2_heuristic
from cpcoach_core.candidates import generate_candidates
from cpcoach_core.features import build_features
from cpcoach_core.popularity import SolveTimes
from cpcoach_core.problems import TAGS, ProblemCatalog, ProblemRecord
from cpcoach_core.rating_history import RatingChangeRecord
from cpcoach_core.reasons import reasons_for
from cpcoach_core.skill import GLOBAL_TAG, build_observations, expected_solve
from cpcoach_core.user_state import UserState, build_user_state

from ..db.models import CFHandle
from ..db.session import SessionFactory
from ..errors import APIError
from ..ml_runtime.model import LoadedModel
from ..repositories import recommendations as repo
from ..repositories.handles import get_handle
from ..repositories.history import load_problem_records, load_user_history
from ..schemas.recommendations import (
    FallbackReason,
    ModelCard,
    OnlineHitRate,
    Reason,
    Recommendations,
    RecommendedProblem,
    Skills,
    Strategy,
    TagSkill,
)
from .analytics import ExpectedRates, problem_url
from .codeforces import utcnow

logger = structlog.stdlib.get_logger(__name__)

TOP_K = 10
MIN_SUBMISSIONS = 30  # PLAN.md §5.6 cold start


@dataclass(frozen=True)
class CatalogView:
    key: tuple[int, str, str]
    catalog: ProblemCatalog[int]
    popularity: SolveTimes
    contest_names: dict[int, str]


@dataclass(frozen=True)
class Computed:
    """A freshly computed list (before storing)."""

    strategy: Strategy
    fallback_reason: FallbackReason | None
    items: list[repo.NewItem]


def build_catalog_view(
    key: tuple[int, str, str], records: list[ProblemRecord[int]], model: LoadedModel
) -> CatalogView:
    catalog = ProblemCatalog.build(records)
    by_key = {r.key: r for r in records}
    stats = model.bundle.problem_stats
    popularity = stats.solve_times(catalog, (by_key[k].index for k in catalog.keys))
    names = {r.contest_id: r.contest_name for r in records if r.contest_id and r.contest_name}
    return CatalogView(key=key, catalog=catalog, popularity=popularity, contest_names=names)


def is_cold_start(state: UserState[int], n_submissions: int) -> bool:
    return n_submissions < MIN_SUBMISSIONS or not any(a.is_chosen for a in state.attempts)


def compute_list(
    view: CatalogView,
    model: LoadedModel,
    submissions: list[SubmissionRecord[int]],
    rating_changes: list[RatingChangeRecord],
    *,
    as_of: int,
    requested: Strategy,
) -> tuple[Computed, UserState[int]]:
    """CPU-bound (run in the threadpool): state, candidates, features, scores, reasons."""
    catalog = view.catalog
    state = build_user_state(
        submissions, rating_changes, catalog, as_of=as_of, params=model.bundle.skill
    )
    strategy: Strategy = requested
    fallback: FallbackReason | None = None
    if requested == "ltr" and not model.use_ranker:
        strategy, fallback = "baseline", "gate_failed"
    elif requested == "ltr" and is_cold_start(state, len(submissions)):
        strategy, fallback = "baseline", "cold_start"

    counts = view.popularity.counts_at(as_of)
    cands = generate_candidates(state, catalog, counts)
    if len(cands) == 0:
        return Computed(strategy, fallback, []), state
    x = build_features(state, catalog, cands.rows, counts)
    scores: npt.NDArray[np.float64] = (
        model.predict(x) if strategy == "ltr" else b2_heuristic(state, catalog, cands.rows)
    )
    order = np.lexsort((cands.rows, -scores))[:TOP_K]
    items = [
        repo.NewItem(
            problem_id=int(catalog.keys[int(cands.rows[i])]),
            score=float(scores[i]),
            reasons=[
                r.to_dict()
                for r in reasons_for(
                    state, catalog, int(cands.rows[i]), x[i], contest_names=view.contest_names
                )
            ],
        )
        for i in order
    ]
    return Computed(strategy, fallback, items), state


def expected_tag_band(
    state: UserState[int], catalog: ProblemCatalog[int], width: int
) -> ExpectedRates:
    """What the skill model expects from the user's **overall** level for the attempts they
    made, aggregated like ``GET /analytics/tags`` (bands ``floor(rating / width) * width``).

    Each attempt is predicted at its own time and context without the per-tag offsets
    (``core.skill.expected_solve``), so a tag or band whose observed solve rate falls short of
    this is weaker than the user's level would suggest; with the offsets the weak tags would be
    explained away.
    """
    obs = build_observations(state.attempts, catalog, state.history, as_of=state.as_of)
    if len(obs) == 0:
        return ExpectedRates({}, {})
    p = expected_solve(state.skill, obs)
    band = (np.floor(obs.difficulty / width) * width).astype(np.int64)
    cells: dict[tuple[str | None, int], float] = {}
    rows: dict[str, float] = {}
    columns: list[tuple[str | None, npt.NDArray[np.bool_]]] = [(None, np.ones(len(obs), bool))]
    columns += [(tag, obs.tags[:, j]) for j, tag in enumerate(TAGS)]
    for tag, mask in columns:
        if not mask.any():
            continue
        if tag is not None:
            rows[tag] = float(p[mask].mean())
        for b in np.unique(band[mask]):
            sel = mask & (band == b)
            cells[(tag, int(b))] = float(p[sel].mean())
    return ExpectedRates(cells, rows)


def skill_rows(state: UserState[int]) -> list[repo.SkillRow]:
    """``skill_estimates`` rows: ``_global`` (offset sd 0 by definition), then every tag."""
    fit = state.skill
    offset_sd = {tag: float(fit.delta_sigma[i]) for i, tag in enumerate(TAGS)}
    return [repo.SkillRow(t, th, sg, offset_sd.get(t, 0.0), n) for t, th, sg, n in fit.as_rows()]


class RecommenderService:
    def __init__(
        self,
        sessions: SessionFactory,
        model: LoadedModel,
        *,
        clock: Callable[[], datetime] = utcnow,
    ) -> None:
        self._sessions = sessions
        self.model = model
        self._clock = clock
        self._catalog: CatalogView | None = None
        self._catalog_lock = asyncio.Lock()

    # ------------------------------------------------------------------ catalog
    async def catalog(self) -> CatalogView:
        async with self._sessions() as session:
            key = await repo.catalog_version(session)
        if self._catalog is not None and self._catalog.key == key:
            return self._catalog
        async with self._catalog_lock:
            if self._catalog is None or self._catalog.key != key:
                async with self._sessions() as session:
                    records = await load_problem_records(session)
                self._catalog = await run_in_threadpool(
                    build_catalog_view, key, records, self.model
                )
                logger.info("catalog loaded", problems=len(self._catalog.catalog))
            return self._catalog

    # ------------------------------------------------------------------ helpers
    async def _handle(self, handle: str) -> CFHandle:
        async with self._sessions() as session:
            row = await get_handle(session, handle)
        if row is None or row.last_synced_at is None:
            raise APIError(404, "not_synced", f"Handle {handle!r} has not been synced yet.")
        return row

    async def _state_inputs(
        self, handle_id: int
    ) -> tuple[list[SubmissionRecord[int]], list[RatingChangeRecord]]:
        async with self._sessions() as session:
            history = await load_user_history(session, handle_id)
        return history.submissions, history.rating_changes

    async def _refit_skills(self, row: CFHandle, view: CatalogView) -> datetime:
        subs, changes = await self._state_inputs(row.id)
        now = self._clock()
        state = await run_in_threadpool(
            build_user_state,
            subs,
            changes,
            view.catalog,
            as_of=int(now.timestamp()),
            params=self.model.bundle.skill,
        )
        async with self._sessions.begin() as session:
            await repo.replace_skills(
                session,
                row.id,
                skill_rows(state),
                model_version=self.model.version,
                computed_at=now,
            )
        return now

    # ------------------------------------------------------------------ heatmap baseline
    async def expected_rates(self, handle_id: int, width: int) -> ExpectedRates:
        """``expected_tag_band`` for a synced handle as of now (the dashboard heatmap's
        "vs expected" mode)."""
        view = await self.catalog()
        subs, changes = await self._state_inputs(handle_id)
        now = int(self._clock().timestamp())

        def compute() -> ExpectedRates:
            state = build_user_state(
                subs, changes, view.catalog, as_of=now, params=self.model.bundle.skill
            )
            return expected_tag_band(state, view.catalog, width)

        return await run_in_threadpool(compute)

    # ------------------------------------------------------------------ skills
    async def skills(self, handle: str) -> Skills:
        row = await self._handle(handle)
        async with self._sessions() as session:
            stored = await repo.load_skills(session, row.id)
        if not stored or any(
            s.model_version != self.model.version or s.delta_sigma is None for s in stored
        ):
            await self._refit_skills(row, await self.catalog())
            async with self._sessions() as session:
                stored = await repo.load_skills(session, row.id)
        by_tag = {s.tag: s for s in stored}
        g = by_tag[GLOBAL_TAG]

        def out(tag: str) -> TagSkill:
            s = by_tag[tag]
            return TagSkill(
                tag=tag,
                theta=s.theta,
                sigma=s.sigma,
                n_obs=s.n_obs,
                delta=s.theta - g.theta,
                delta_sigma=s.delta_sigma,
            )

        tags = sorted((out(t) for t in TAGS if t in by_tag), key=lambda t: (t.delta, t.tag))
        return Skills(
            handle=row.handle,
            model_version=g.model_version,
            computed_at=g.computed_at,
            rating=row.rating,
            global_skill=out(GLOBAL_TAG),
            tags=tags,
        )

    # ------------------------------------------------------------------ recommendations
    def _served(self, requested: Strategy) -> Strategy:
        return "baseline" if requested == "ltr" and not self.model.use_ranker else requested

    async def recommendations(self, handle: str, requested: Strategy) -> Recommendations:
        row = await self._handle(handle)
        today = self._clock().astimezone(UTC).date()
        served = self._served(requested)
        version = self.model.version
        stored = await self._stored(row.id, today, requested, served)
        cached = stored is not None
        if stored is None:
            view = await self.catalog()
            subs, changes = await self._state_inputs(row.id)
            now = self._clock()
            computed, _ = await run_in_threadpool(
                compute_list,
                view,
                self.model,
                subs,
                changes,
                as_of=int(now.timestamp()),
                requested=requested,
            )
            async with self._sessions.begin() as session:
                inserted = await repo.insert_list(
                    session,
                    handle_id=row.id,
                    for_date=today,
                    strategy=computed.strategy,
                    model_version=version,
                    fallback_reason=computed.fallback_reason,
                    generated_at=now,
                    items=computed.items,
                )
                if not inserted and computed.fallback_reason == "cold_start":
                    # Today's B2 list already exists (a baseline request came first): mark it
                    # so later ltr requests of this cold-start handle reuse it.
                    await repo.set_fallback_reason(
                        session, row.id, today, computed.strategy, version, "cold_start"
                    )
            async with self._sessions() as session:
                stored = await repo.get_active_list(
                    session, row.id, today, computed.strategy, version
                )
            assert stored is not None
        return self._response(row.handle, requested, stored, cached)

    async def _stored(
        self, handle_id: int, today: date, requested: Strategy, served: Strategy
    ) -> repo.StoredList | None:
        """An active list serving this request. A cold-start user's ``ltr`` request is served by
        their baseline list (stored with ``fallback_reason="cold_start"``)."""
        async with self._sessions() as session:
            lst = await repo.get_active_list(session, handle_id, today, served, self.model.version)
            if lst is None and served == "ltr":
                base = await repo.get_active_list(
                    session, handle_id, today, "baseline", self.model.version
                )
                if base is not None and base.fallback_reason == "cold_start":
                    lst = base
        return lst

    def _response(
        self, handle: str, requested: Strategy, lst: repo.StoredList, cached: bool
    ) -> Recommendations:
        strategy = cast(Strategy, lst.strategy)
        fallback: FallbackReason | None = None
        if requested == "ltr" and strategy == "baseline":
            fallback = (
                "gate_failed"
                if not self.model.use_ranker
                else cast(FallbackReason, lst.fallback_reason or "cold_start")
            )
        items = []
        for it in lst.items:
            reasons = [Reason.model_validate(r) for r in it.reasons]
            chance = next((r.data.get("p") for r in reasons if r.kind == "solve_chance"), None)
            items.append(
                RecommendedProblem(
                    rank=it.rank,
                    contest_id=it.contest_id,
                    index=it.index,
                    name=it.name,
                    rating=it.rating,
                    tags=it.tags,
                    url=problem_url(it.contest_id, it.index),
                    score=it.score,
                    est_solve_chance=None if chance is None else float(chance),
                    is_upsolve=any(r.kind == "upsolve" for r in reasons),
                    reasons=reasons,
                    solved_at=it.solved_at,
                )
            )
        return Recommendations(
            handle=handle,
            for_date=lst.for_date,
            requested_strategy=requested,
            strategy=strategy,
            fallback_reason=fallback,
            model_version=lst.model_version,
            generated_at=lst.generated_at,
            cached=cached,
            items=items,
        )

    # ------------------------------------------------------------------ after a sync
    async def on_synced(self, handle_id: int) -> None:
        now = self._clock()
        async with self._sessions.begin() as session:
            solved = await repo.mark_solved(session, handle_id)
            superseded = await repo.supersede_lists(
                session, handle_id, now.astimezone(UTC).date(), now
            )
        async with self._sessions() as session:
            row = await session.get(CFHandle, handle_id)
        assert row is not None
        await self._refit_skills(row, await self.catalog())
        logger.info(
            "post-sync refresh",
            handle=row.handle,
            items_marked_solved=solved,
            lists_superseded=superseded,
        )

    # ------------------------------------------------------------------ model card
    async def model_card(self) -> ModelCard:
        meta: dict[str, Any] = self.model.bundle.metadata
        async with self._sessions() as session:
            rows = await repo.hit_rates(session, self._clock())
        splits = {k: v for k, v in meta["splits"].items() if k in ("train", "validation", "test")}
        return ModelCard(
            model_version=self.model.version,
            gate_passed=self.model.bundle.gate_passed,
            default_strategy="ltr" if self.model.use_ranker else "baseline",
            snapshot=meta["snapshot"],
            crawl_date=meta["crawl_date"],
            git_sha=meta.get("git_sha"),
            created_at=meta["created_at"],
            splits=splits,
            k=meta["metrics"]["k"],
            test_metrics=meta["metrics"]["test"],
            headline_pair=meta["headline"]["pair"],
            gate=meta["gate"],
            skill_model_test=meta["metrics"].get("skill_model_test"),
            n_features=meta["n_features"],
            online_hit_window_days=repo.HIT_WINDOW.days,
            online=[
                OnlineHitRate(
                    strategy=cast(Strategy, r.strategy),
                    lists=r.lists,
                    handles=r.handles,
                    items=r.items,
                    hits=r.hits,
                    hit_rate=r.hits / r.items if r.items else None,
                )
                for r in rows
            ],
        )
