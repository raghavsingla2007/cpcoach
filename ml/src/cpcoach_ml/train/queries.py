"""Ranking queries (user u, anchor T) with graded labels (PLAN.md §5.3, roadmap task 24).

**Anchors.** For every sampled user and every calendar month that overlaps a split's anchor
window (``splits.py``), one anchor T is drawn uniformly inside (month ∩ window), with an RNG
seeded by (seed, handle, month): at most one anchor per user per month, reproducible, and
independent of processing order. A draw is *not* retried if it is ineligible.

**Eligibility.** u has >= ``min_prior_submissions`` (30) submissions at or before T, and at
least one **graded positive** in (T, T + 14 d].

**Positives and graded labels.** A positive is a rated catalog problem whose *first* solve by
u (any context) falls in (T, T + 14 d] and comes from a chosen context (practice, virtual or
upsolve; PLAN.md §5.1). Problems u had solved by T are never positives; contest solves are
assigned, not chosen, so they are not positives either. With R_u the bonus-corrected
(``core.rating_history``) rating as of T (the skill estimate if unrated, as in ``UserState``):

====== =====================================================================
Grade  Meaning
====== =====================================================================
0      not a positive (every other candidate)
1      solved, d_p < R_u - 200
2      solved, R_u - 200 <= d_p <= R_u + 100
3      solved, d_p > R_u + 100, **or** solved after >= 1 wrong submission on the
       problem (any context, before the accepted one)
====== =====================================================================

Labels only read submissions made up to T + 14 d (``LabelIndex.build`` may be given the full
history: later submissions cannot change a first solve inside the window, its context, or the
wrong submissions before it; the leakage test checks this).

**Per query** (``core`` code shared with serving): ``build_user_state`` as of T, as-of-T
popularity, ``generate_candidates`` (<= 200), ``build_features``, and the B1/B2/B3 baseline
scores. Positives outside the candidates count against candidate recall.

**Splits.** Train queries are capped at ``max_train_queries`` (uniform sample, fixed seed);
validation and test keep every eligible query. Output: ``<data_dir>/<snapshot>/{split}.npz``
and ``meta.json`` (gitignored).
"""

from __future__ import annotations

import json
import logging
import os
import time
import zlib
from collections.abc import Hashable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from cpcoach_core.attempts import SubmissionRecord, build_attempts, is_wrong
from cpcoach_core.baselines import b1_popularity, b2_heuristic, b3_recency
from cpcoach_core.candidates import generate_candidates
from cpcoach_core.features import FEATURE_NAMES, build_features
from cpcoach_core.popularity import SolveTimes
from cpcoach_core.problems import ProblemCatalog
from cpcoach_core.rating_history import RatingChangeRecord
from cpcoach_core.skill import SkillParams
from cpcoach_core.user_state import build_user_state

from ..dataset.load import iter_users, load_catalog, read_manifest, sampled_handles
from ..splits import DAY, Splits, Window
from .config import RankingConfig

logger = logging.getLogger(__name__)

SPLIT_NAMES = ("train", "validation", "test")
GRADE_BELOW = 200.0  # grade 1 below R_u - 200
GRADE_ABOVE = 100.0  # grade 3 above R_u + 100
N_GRADES = 4
META_FILE = "meta.json"
_SHIFT = 31  # (row << 31) | unix time: one sortable int64 key (times < 2^31 until 2038)

IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]
FloatArray = npt.NDArray[np.float64]


# --------------------------------------------------------------------------- labels
@dataclass(frozen=True)
class LabelIndex:
    """One user's first solve per catalog row and wrong-submission times (for labels)."""

    rows: IntArray  # catalog rows the user solved, ascending
    first_solve_at: IntArray
    first_solve_chosen: BoolArray  # the first solve came from practice/virtual/upsolve
    wrong_keys: IntArray  # sorted (row << 31) | created_at of every wrong submission

    @classmethod
    def build[P: Hashable](
        cls,
        submissions: Iterable[SubmissionRecord[P]],
        catalog: ProblemCatalog[P],
        *,
        as_of: int | None = None,
    ) -> LabelIndex:
        subs = [s for s in submissions if as_of is None or s.created_at <= as_of]
        attempts = build_attempts(subs)
        first: dict[int, tuple[int, bool]] = {}
        for a, r in zip(attempts, catalog.rows_of(a.problem for a in attempts), strict=True):
            if r < 0 or a.solved_at is None:
                continue
            row = int(r)
            cur = first.get(row)
            if cur is None or a.solved_at < cur[0]:
                first[row] = (a.solved_at, a.is_chosen)
            elif a.solved_at == cur[0] and a.is_chosen:
                first[row] = (cur[0], True)
        rows = np.array(sorted(first), dtype=np.int64)
        wrong = [s for s in subs if is_wrong(s.verdict)]
        w_rows = catalog.rows_of(s.problem for s in wrong)
        w_times = np.array([s.created_at for s in wrong], dtype=np.int64)
        known = w_rows >= 0
        return cls(
            rows=rows,
            first_solve_at=np.array([first[int(r)][0] for r in rows], dtype=np.int64),
            first_solve_chosen=np.array([first[int(r)][1] for r in rows], dtype=np.bool_),
            wrong_keys=np.sort((w_rows[known] << _SHIFT) | w_times[known]),
        )

    def window_mask(self, t: int, window_s: int) -> BoolArray:
        """First solves in (t, t + window] from a chosen context (any catalog problem)."""
        at = self.first_solve_at
        out: BoolArray = (at > t) & (at <= t + window_s) & self.first_solve_chosen
        return out

    def n_wrong_before(self, rows: IntArray, at: IntArray) -> IntArray:
        """Wrong submissions on each row strictly before the matching time."""
        lo = np.searchsorted(self.wrong_keys, rows << _SHIFT, side="left")
        hi = np.searchsorted(self.wrong_keys, (rows << _SHIFT) | at, side="left")
        out: IntArray = (hi - lo).astype(np.int64)
        return out


@dataclass(frozen=True)
class WindowLabels:
    """Graded positives of one query (rated problems only), ascending by row."""

    rows: IntArray
    grade: npt.NDArray[np.int8]
    solved_at: IntArray
    n_wrong: IntArray
    n_unrated: int  # chosen first solves in the window on unrated problems (not labelled)

    def grades_for(self, rows: IntArray) -> npt.NDArray[np.int8]:
        """Grade of each of ``rows`` (0 if not a positive)."""
        out = np.zeros(len(rows), dtype=np.int8)
        if len(self.rows) == 0 or len(rows) == 0:
            return out
        pos = np.minimum(np.searchsorted(self.rows, rows), len(self.rows) - 1)
        hit = self.rows[pos] == rows
        out[hit] = self.grade[pos[hit]]
        return out


def grade(difficulty: FloatArray, rating: float, n_wrong: IntArray) -> npt.NDArray[np.int8]:
    """Graded label of solved problems (PLAN.md §5.3 table)."""
    g = np.where(
        difficulty < rating - GRADE_BELOW, 1, np.where(difficulty <= rating + GRADE_ABOVE, 2, 3)
    )
    out: npt.NDArray[np.int8] = np.where(n_wrong >= 1, 3, g).astype(np.int8)
    return out


def window_labels[P: Hashable](
    index: LabelIndex, catalog: ProblemCatalog[P], *, t: int, window_s: int, rating: float
) -> WindowLabels:
    m = index.window_mask(t, window_s)
    rows, at = index.rows[m], index.first_solve_at[m]
    d = catalog.rating[rows]
    rated = ~np.isnan(d)
    rows, at, d = rows[rated], at[rated], d[rated]
    n_wrong = index.n_wrong_before(rows, at)
    return WindowLabels(
        rows=rows,
        grade=grade(d, rating, n_wrong),
        solved_at=at,
        n_wrong=n_wrong,
        n_unrated=int((~rated).sum()),
    )


def n_graded_positives[P: Hashable](
    index: LabelIndex, catalog: ProblemCatalog[P], *, t: int, window_s: int
) -> int:
    """Number of positives (eligibility does not depend on R_u, only the grades do)."""
    rows = index.rows[index.window_mask(t, window_s)]
    return int((~np.isnan(catalog.rating[rows])).sum())


# --------------------------------------------------------------------------- anchors
def month_anchors(window: Window, handle: str, seed: int) -> list[int]:
    """One uniformly drawn anchor per calendar month overlapping ``window`` (inclusive)."""
    out: list[int] = []
    start = datetime.fromtimestamp(window.start, UTC)
    y, m = start.year, start.month
    while True:
        month_start = int(datetime(y, m, 1, tzinfo=UTC).timestamp())
        ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
        next_start = int(datetime(ny, nm, 1, tzinfo=UTC).timestamp())
        if month_start > window.end:
            break
        lo, hi = max(window.start, month_start), min(window.end, next_start - 1)
        if lo <= hi:
            rng = np.random.default_rng([seed, zlib.crc32(handle.encode()), y * 12 + m])
            out.append(int(rng.integers(lo, hi + 1)))
        y, m = ny, nm
    return out


# --------------------------------------------------------------------------- one query
@dataclass
class QueryRows:
    """Candidates of one query: features, labels, baseline scores and summary numbers."""

    x: npt.NDArray[np.float32]
    y: npt.NDArray[np.int8]
    row: IntArray
    b1: FloatArray
    b2: FloatArray
    b3: FloatArray
    rating: float
    rated: bool
    n_pos: int  # graded positives, including those outside the candidates
    n_pos_future: int  # ... on problems from contests that started after T
    pos_grades: IntArray  # (N_GRADES,) grade counts over all positives
    n_unrated_solves: int
    n_eligible_window: int


def build_query[P: Hashable](
    submissions: Sequence[SubmissionRecord[P]],
    rating_changes: Sequence[RatingChangeRecord],
    catalog: ProblemCatalog[P],
    popularity: SolveTimes,
    *,
    t: int,
    window_s: int,
    params: SkillParams,
    index: LabelIndex | None = None,
) -> QueryRows:
    """Everything for query (u, T). ``index`` may be prebuilt from the full history."""
    state = build_user_state(submissions, rating_changes, catalog, as_of=t, params=params)
    counts = popularity.counts_at(t)
    cands = generate_candidates(state, catalog, counts)
    labels = window_labels(
        index if index is not None else LabelIndex.build(submissions, catalog, as_of=t + window_s),
        catalog,
        t=t,
        window_s=window_s,
        rating=state.rating,
    )
    start = catalog.contest_start[labels.rows]
    return QueryRows(
        x=build_features(state, catalog, cands.rows, counts),
        y=labels.grades_for(cands.rows),
        row=cands.rows,
        b1=b1_popularity(counts, cands.rows),
        b2=b2_heuristic(state, catalog, cands.rows),
        b3=b3_recency(catalog, counts, cands.rows, t),
        rating=state.rating,
        rated=state.rated,
        n_pos=len(labels.rows),
        n_pos_future=int(np.sum(~(start <= t))),  # NaN start (unknown) counts as unreachable
        pos_grades=np.bincount(labels.grade, minlength=N_GRADES).astype(np.int64),
        n_unrated_solves=labels.n_unrated,
        n_eligible_window=cands.n_eligible_window,
    )


# --------------------------------------------------------------------------- split container
_ROW_ARRAYS = ("X", "y", "row", "b1", "b2", "b3")
_QUERY_ARRAYS = (
    "q_user",
    "q_anchor",
    "q_rating",
    "q_rated",
    "q_start",
    "q_n_pos",
    "q_n_pos_future",
    "q_pos_grades",
    "q_n_unrated_solves",
    "q_n_eligible_window",
)


@dataclass
class RankingSplit:
    """All queries of one split. Rows are grouped by query: query q owns rows
    ``q_start[q]:q_start[q + 1]``."""

    name: str
    X: npt.NDArray[np.float32]
    y: npt.NDArray[np.int8]
    row: IntArray
    b1: FloatArray
    b2: FloatArray
    b3: FloatArray
    q_user: npt.NDArray[np.int32]
    q_anchor: IntArray
    q_rating: FloatArray
    q_rated: BoolArray
    q_start: IntArray  # (n_queries + 1,)
    q_n_pos: IntArray
    q_n_pos_future: IntArray
    q_pos_grades: IntArray  # (n_queries, N_GRADES)
    q_n_unrated_solves: IntArray
    q_n_eligible_window: IntArray

    @property
    def n_queries(self) -> int:
        return len(self.q_user)

    @property
    def group_sizes(self) -> IntArray:
        out: IntArray = np.diff(self.q_start)
        return out

    @property
    def qid(self) -> IntArray:
        out: IntArray = np.repeat(np.arange(self.n_queries, dtype=np.int64), self.group_sizes)
        return out

    def q_n_pos_cand(self) -> IntArray:
        """Positives among each query's candidates."""
        out: IntArray = np.bincount(
            self.qid, weights=(self.y > 0).astype(np.float64), minlength=self.n_queries
        ).astype(np.int64)
        return out

    def subset(self, queries: IntArray) -> RankingSplit:
        """The given queries (in that order)."""
        sizes = self.group_sizes[queries]
        rows = (
            np.concatenate([np.arange(self.q_start[q], self.q_start[q + 1]) for q in queries])
            if len(queries)
            else np.zeros(0, dtype=np.int64)
        )
        return RankingSplit(
            name=self.name,
            **{a: getattr(self, a)[rows] for a in _ROW_ARRAYS},
            **{a: getattr(self, a)[queries] for a in _QUERY_ARRAYS if a != "q_start"},
            q_start=np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64),
        )

    @classmethod
    def from_queries(
        cls, name: str, keys: Sequence[tuple[int, int]], queries: Sequence[QueryRows]
    ) -> RankingSplit:
        """``keys``: (user index, anchor) of each query, same order as ``queries``."""
        n_features = len(FEATURE_NAMES)
        sizes = np.array([len(q.row) for q in queries], dtype=np.int64)

        def cat(f: str, dtype: Any, shape: tuple[int, ...] = ()) -> Any:
            if not queries:
                return np.zeros((0, *shape), dtype=dtype)
            return np.concatenate([getattr(q, f) for q in queries]).astype(dtype, copy=False)

        return cls(
            name=name,
            X=(
                np.concatenate([q.x for q in queries])
                if queries
                else np.zeros((0, n_features), dtype=np.float32)
            ),
            y=cat("y", np.int8),
            row=cat("row", np.int64),
            b1=cat("b1", np.float64),
            b2=cat("b2", np.float64),
            b3=cat("b3", np.float64),
            q_user=np.array([k[0] for k in keys], dtype=np.int32),
            q_anchor=np.array([k[1] for k in keys], dtype=np.int64),
            q_rating=np.array([q.rating for q in queries], dtype=np.float64),
            q_rated=np.array([q.rated for q in queries], dtype=np.bool_),
            q_start=np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64),
            q_n_pos=np.array([q.n_pos for q in queries], dtype=np.int64),
            q_n_pos_future=np.array([q.n_pos_future for q in queries], dtype=np.int64),
            q_pos_grades=(
                np.stack([q.pos_grades for q in queries])
                if queries
                else np.zeros((0, N_GRADES), dtype=np.int64)
            ),
            q_n_unrated_solves=np.array([q.n_unrated_solves for q in queries], dtype=np.int64),
            q_n_eligible_window=np.array([q.n_eligible_window for q in queries], dtype=np.int64),
        )

    @classmethod
    def concat(cls, name: str, parts: Sequence[RankingSplit]) -> RankingSplit:
        if not parts:
            return cls.from_queries(name, [], [])
        sizes = np.concatenate([p.group_sizes for p in parts])
        return cls(
            name=name,
            **{a: np.concatenate([getattr(p, a) for p in parts]) for a in _ROW_ARRAYS},
            **{
                a: np.concatenate([getattr(p, a) for p in parts])
                for a in _QUERY_ARRAYS
                if a != "q_start"
            },
            q_start=np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64),
        )

    def save(self, path: Path) -> None:
        np.savez(path, **{a: getattr(self, a) for a in (*_ROW_ARRAYS, *_QUERY_ARRAYS)})

    @classmethod
    def load(cls, path: Path, name: str | None = None) -> RankingSplit:
        with np.load(path, allow_pickle=False) as z:
            return cls(name=name or path.stem, **{a: z[a] for a in (*_ROW_ARRAYS, *_QUERY_ARRAYS)})


# --------------------------------------------------------------------------- workers
@dataclass
class _WorkerContext:
    snapshot_dir: Path
    catalog: ProblemCatalog[str]
    window_s: int
    min_prior: int
    params: SkillParams
    popularity: SolveTimes | None = None


_CTX: _WorkerContext | None = None


def _init_worker(
    snapshot_dir: Path,
    window_s: int,
    min_prior: int,
    params: SkillParams,
    popularity_path: Path | None,
) -> None:
    global _CTX
    popularity = None
    if popularity_path is not None:
        with np.load(popularity_path, allow_pickle=False) as z:
            popularity = SolveTimes(
                n_rows=int(z["n_rows"]), rows=z["rows"].copy(), times=z["times"].copy()
            )
    _CTX = _WorkerContext(
        snapshot_dir=snapshot_dir,
        catalog=load_catalog(snapshot_dir),
        window_s=window_s,
        min_prior=min_prior,
        params=params,
        popularity=popularity,
    )


@dataclass
class _ScanResult:
    eligible: list[tuple[str, int, int]] = field(default_factory=list)  # (split, user, T)
    considered: dict[str, int] = field(default_factory=dict)
    solve_rows: list[IntArray] = field(default_factory=list)
    solve_times: list[IntArray] = field(default_factory=list)


def _scan_chunk(
    users: Sequence[tuple[int, str]], anchors: dict[str, dict[int, list[int]]]
) -> _ScanResult:
    """Eligibility of every drawn anchor + every user's first solves (for popularity)."""
    assert _CTX is not None
    ctx = _CTX
    by_handle = {h: i for i, h in users}
    out = _ScanResult(considered=dict.fromkeys(SPLIT_NAMES, 0))
    for u in iter_users(ctx.snapshot_dir, list(by_handle)):
        ui = by_handle[u.handle]
        index = LabelIndex.build(u.submissions, ctx.catalog)
        out.solve_rows.append(index.rows)
        out.solve_times.append(index.first_solve_at)
        times = np.sort(np.array([s.created_at for s in u.submissions], dtype=np.int64))
        for split in SPLIT_NAMES:
            for t in anchors[split].get(ui, []):
                out.considered[split] += 1
                if int(np.searchsorted(times, t, side="right")) < ctx.min_prior:
                    continue
                if n_graded_positives(index, ctx.catalog, t=t, window_s=ctx.window_s) >= 1:
                    out.eligible.append((split, ui, t))
    return out


def _build_chunk(
    users: Sequence[tuple[int, str]], queries: Sequence[tuple[str, int, int]]
) -> dict[str, tuple[list[tuple[int, int]], list[QueryRows]]]:
    assert _CTX is not None and _CTX.popularity is not None
    ctx = _CTX
    popularity = _CTX.popularity
    by_handle = {h: i for i, h in users}
    wanted: dict[int, list[tuple[str, int]]] = {}
    for split, ui, t in queries:
        wanted.setdefault(ui, []).append((split, t))
    out: dict[str, tuple[list[tuple[int, int]], list[QueryRows]]] = {
        s: ([], []) for s in SPLIT_NAMES
    }
    for u in iter_users(ctx.snapshot_dir, list(by_handle)):
        ui = by_handle[u.handle]
        if ui not in wanted:
            continue
        index = LabelIndex.build(u.submissions, ctx.catalog)
        for split, t in sorted(wanted[ui], key=lambda x: x[1]):
            q = build_query(
                u.submissions,
                u.rating_changes,
                ctx.catalog,
                popularity,
                t=t,
                window_s=ctx.window_s,
                params=ctx.params,
                index=index,
            )
            out[split][0].append((ui, t))
            out[split][1].append(q)
    return out


def _chunks(n: int, size: int) -> list[range]:
    return [range(i, min(n, i + size)) for i in range(0, n, size)]


def _pool(workers: int, initargs: tuple[Any, ...]) -> ProcessPoolExecutor:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    return ProcessPoolExecutor(
        workers, mp_context=get_context("spawn"), initializer=_init_worker, initargs=initargs
    )


# --------------------------------------------------------------------------- the dataset
@dataclass
class RankingDataset:
    out_dir: Path
    meta: dict[str, Any]


def load_skill_params(path: Path) -> SkillParams:
    doc = json.loads(path.read_text("utf-8"))
    return SkillParams.from_dict(doc["params"])


def dataset_dir(cfg: RankingConfig, snapshot_dir: Path) -> Path:
    return cfg.data_dir / snapshot_dir.name


def build_ranking_dataset(
    snapshot_dir: Path,
    cfg: RankingConfig,
    splits: Splits,
    *,
    out_dir: Path | None = None,
    params: SkillParams | None = None,
    chunk_size: int = 25,
) -> RankingDataset:
    t_start = time.perf_counter()
    manifest = read_manifest(snapshot_dir)
    out_dir = out_dir or dataset_dir(cfg, snapshot_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    params = params or load_skill_params(cfg.skill_params)
    window_s = cfg.label_window_days * DAY
    handles = sampled_handles(snapshot_dir)
    windows = {w.name: w for w in splits}
    anchors = {
        s: {i: month_anchors(windows[s], h, cfg.seed) for i, h in enumerate(handles)}
        for s in SPLIT_NAMES
    }
    chunks = [[(i, handles[i]) for i in r] for r in _chunks(len(handles), chunk_size)]
    workers = max(1, min(cfg.workers, len(chunks)))

    # ---- phase 1: eligibility + first solves (popularity)
    base_args = (snapshot_dir, window_s, cfg.min_prior_submissions, params)
    scans = _run(
        workers,
        (*base_args, None),
        _scan_chunk,
        [(c, {s: {i: anchors[s][i] for i, _ in c} for s in SPLIT_NAMES}) for c in chunks],
    )
    considered = {s: sum(r.considered[s] for r in scans) for s in SPLIT_NAMES}
    eligible = {
        s: [(ui, t) for r in scans for sp, ui, t in r.eligible if sp == s] for s in SPLIT_NAMES
    }
    n_catalog = len(load_catalog(snapshot_dir))
    popularity = SolveTimes(
        n_rows=n_catalog,
        rows=np.concatenate([a for r in scans for a in r.solve_rows] or [np.zeros(0, np.int64)]),
        times=np.concatenate([a for r in scans for a in r.solve_times] or [np.zeros(0, np.int64)]),
    )
    pop_path = out_dir / "popularity.npz"
    np.savez(pop_path, n_rows=np.int64(n_catalog), rows=popularity.rows, times=popularity.times)
    t_scan = time.perf_counter() - t_start
    logger.info(
        "eligibility scanned",
        extra={
            **{f"{s}_considered": considered[s] for s in SPLIT_NAMES},
            **{f"{s}_eligible": len(eligible[s]) for s in SPLIT_NAMES},
            "seconds": round(t_scan, 1),
        },
    )

    # ---- cap the training queries (uniform, fixed seed); keep every val/test query
    selected = dict(eligible)
    train = eligible["train"]
    if len(train) > cfg.max_train_queries:
        rng = np.random.default_rng(cfg.seed)
        pick = np.sort(rng.choice(len(train), cfg.max_train_queries, replace=False))
        selected["train"] = [train[i] for i in pick]

    # ---- phase 2: candidates, features, labels, baselines
    per_user: dict[int, list[tuple[str, int, int]]] = {}
    for s in SPLIT_NAMES:
        for ui, t in selected[s]:
            per_user.setdefault(ui, []).append((s, ui, t))
    jobs = [(c, [q for i, _ in c for q in per_user.get(i, [])]) for c in chunks]
    jobs = [j for j in jobs if j[1]]
    t1 = time.perf_counter()
    built = _run(workers, (*base_args, pop_path), _build_chunk, jobs)
    t_build = time.perf_counter() - t1

    meta: dict[str, Any] = {
        "format": 1,
        "snapshot": manifest.get("version"),
        "crawl_date": manifest.get("crawl_date"),
        "crawl_date_ts": manifest.get("crawl_date_ts"),
        "splits": splits.to_json(),
        "feature_names": list(FEATURE_NAMES),
        "skill_params": params.to_dict(),
        "config": {
            "label_window_days": cfg.label_window_days,
            "min_prior_submissions": cfg.min_prior_submissions,
            "max_train_queries": cfg.max_train_queries,
            "seed": cfg.seed,
        },
        "handles": handles,
        "seconds": {"scan": round(t_scan, 1), "build": round(t_build, 1)},
        "splits_summary": {},
    }
    for s in SPLIT_NAMES:
        parts = [RankingSplit.from_queries(s, b[s][0], b[s][1]) for b in built if b[s][0]]
        split = RankingSplit.concat(s, parts)
        split.save(out_dir / f"{s}.npz")
        meta["splits_summary"][s] = {
            "user_months_considered": considered[s],
            "eligible": len(eligible[s]),
            **summarize_split(split),
        }
        del split, parts
    (out_dir / META_FILE).write_text(json.dumps(meta, indent=2) + "\n", "utf-8")
    logger.info(
        "ranking dataset written",
        extra={
            "out_dir": str(out_dir),
            **{f"{s}_queries": meta["splits_summary"][s]["queries"] for s in SPLIT_NAMES},
            "seconds": round(time.perf_counter() - t_start, 1),
        },
    )
    return RankingDataset(out_dir=out_dir, meta=meta)


def _run(
    workers: int, initargs: tuple[Any, ...], fn: Any, jobs: Sequence[tuple[Any, ...]]
) -> list[Any]:
    if workers <= 1:
        _init_worker(*initargs)
        return [fn(*j) for j in jobs]
    with _pool(workers, initargs) as pool:
        futures = [pool.submit(fn, *j) for j in jobs]
        return [f.result() for f in futures]


def summarize_split(split: RankingSplit) -> dict[str, Any]:
    """Query counts, label distribution and candidate recall of one split."""
    n_pos_cand = split.q_n_pos_cand()
    total_pos = int(split.q_n_pos.sum())
    pos_grades = split.q_pos_grades.sum(axis=0) if split.n_queries else np.zeros(N_GRADES)
    cand_labels = np.bincount(split.y, minlength=N_GRADES) if len(split.y) else np.zeros(N_GRADES)
    with np.errstate(invalid="ignore", divide="ignore"):
        per_query_recall = n_pos_cand / split.q_n_pos
    return {
        "queries": split.n_queries,
        "users": len(np.unique(split.q_user)),
        "rows": len(split.y),
        "mean_candidates": float(split.group_sizes.mean()) if split.n_queries else 0.0,
        "queries_without_positive_candidate": int((n_pos_cand == 0).sum()),
        "unrated_at_t": int((~split.q_rated).sum()),
        "positives": total_pos,
        "positives_in_candidates": int(n_pos_cand.sum()),
        "positives_from_later_contests": int(split.q_n_pos_future.sum()),
        "unrated_problem_solves_unlabelled": int(split.q_n_unrated_solves.sum()),
        "positive_grades": {str(g): int(pos_grades[g]) for g in range(1, N_GRADES)},
        "candidate_labels": {str(g): int(cand_labels[g]) for g in range(N_GRADES)},
        "candidate_recall_pooled": (
            float(n_pos_cand.sum() / total_pos) if total_pos else float("nan")
        ),
        "candidate_recall_mean": (
            float(np.mean(per_query_recall)) if split.n_queries else float("nan")
        ),
    }


def load_split(data_dir: Path, name: str) -> RankingSplit:
    return RankingSplit.load(data_dir / f"{name}.npz", name)


def load_meta(data_dir: Path) -> dict[str, Any]:
    meta: dict[str, Any] = json.loads((data_dir / META_FILE).read_text("utf-8"))
    return meta
