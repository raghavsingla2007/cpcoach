"""Per-tag skill model: IRT with shrinkage and recency weighting (PLAN.md §5.2).

**Model.** For an attempt of user u on problem p in context c at time s::

    P(solve) = sigmoid( k * (B_u(s) + g_u + mean_{t in tags(p)} delta_{u,t} - d_p) + b_c )
    k = ln(10) / 400

* ``d_p`` is the Codeforces problem rating; unrated problems are not observations.
* ``B_u(s)`` is the user's (effective, ``rating_history``) rating as of the attempt, so old
  attempts are judged against the rating the user had *then*. Before the user's first rated
  contest it is their initial rating. A user with no rated contest as of the fit time T is
  **unrated**: ``B_u = 1200`` (the prior mean) and the global offset gets a wide prior, i.e.
  R_u is estimated from solves.
* ``g_u ~ N(0, tau_global^2)`` is the user's global offset from their rating (how they do on
  attempts compared with what their rating predicts). ``R_u(T) + g_u`` is the ``_global``
  skill.
* ``delta_{u,t} ~ N(0, tau^2)`` is the per-tag offset: the **shrinkage** prior keeps tags with
  few attempts at the global skill. ``theta_{u,t} = R_u(T) + g_u + delta_{u,t}``.
* ``b_c`` is a global per-context bias (contest / practice / virtual / upsolve).
* Attempt log-likelihoods are weighted by ``exp(-age / h)``, age = T - first submission, so the
  estimate follows current form (``h = None``: no recency weighting).

**Fit.** Per-user MAP by damped Newton on the convex negative log posterior (<= 38
parameters: ``g`` plus one ``delta`` per tag the user has attempted; unattempted tags keep
their prior). The Laplace approximation (inverse Hessian at the MAP) gives sigma. Fitting one
user takes about a millisecond.

**Variants** (baselines in ``ml/reports/skill.md``): ``use_tags=False`` is the global-only
model; ``use_tags=False, use_global=False`` is rating-only Elo (delta = 0); ``h_days=None``
removes recency weighting.

The globals (tau, h, b_c, ...) are tuned on validation next-attempt log loss in ``ml/`` and
shipped as ``skill.json`` (``SkillParams.to_dict``).
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np
import numpy.typing as npt

from .attempts import Attempt, AttemptContext
from .problems import N_TAGS, TAGS, ProblemCatalog
from .rating_history import RatingHistory

K = math.log(10.0) / 400.0
DAY = 86_400
CONTEXTS: tuple[AttemptContext, ...] = (
    AttemptContext.CONTEST,
    AttemptContext.PRACTICE,
    AttemptContext.VIRTUAL,
    AttemptContext.UPSOLVE,
)
CONTEXT_CODE: dict[AttemptContext, int] = {c: i for i, c in enumerate(CONTEXTS)}
GLOBAL_TAG = "_global"
UNSOLVED = np.iinfo(np.int64).max  # Observations.solved_at of an attempt never solved

FloatArray = npt.NDArray[np.float64]

_MAX_NEWTON_STEPS = 50
_TOL = 1e-4  # rating points


@dataclass(frozen=True, slots=True)
class SkillParams:
    """Global hyperparameters (``skill.json``)."""

    tau: float = 150.0  # prior sd of per-tag offsets (rating points)
    h_days: float | None = 180.0  # recency half-life-ish scale; None = no recency weighting
    b_ctx: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # order of CONTEXTS
    tau_global: float = 200.0  # prior sd of the global offset for rated users
    unrated_mean: float = 1200.0  # prior mean of R_u for users unrated as of T
    unrated_sd: float = 350.0  # prior sd of the global offset for unrated users
    use_tags: bool = True
    use_global: bool = True

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["b_ctx"] = {c.value: b for c, b in zip(CONTEXTS, self.b_ctx, strict=True)}
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> SkillParams:
        b = d.get("b_ctx", {})
        b_ctx = (
            tuple(float(b.get(c.value, 0.0)) for c in CONTEXTS)
            if isinstance(b, Mapping)
            else tuple(float(x) for x in b)
        )
        if len(b_ctx) != len(CONTEXTS):
            raise ValueError("b_ctx must have one bias per context")
        default = cls()
        h = d.get("h_days", default.h_days)
        return cls(
            tau=float(d.get("tau", default.tau)),
            h_days=None if h is None else float(h),
            b_ctx=(b_ctx[0], b_ctx[1], b_ctx[2], b_ctx[3]),
            tau_global=float(d.get("tau_global", default.tau_global)),
            unrated_mean=float(d.get("unrated_mean", default.unrated_mean)),
            unrated_sd=float(d.get("unrated_sd", default.unrated_sd)),
            use_tags=bool(d.get("use_tags", True)),
            use_global=bool(d.get("use_global", True)),
        )


@dataclass(frozen=True, slots=True)
class Observations:
    """A user's attempts on rated problems, as arrays (one row per attempt)."""

    t: npt.NDArray[np.int64]  # first submission (Unix seconds)
    difficulty: FloatArray  # problem rating d_p
    rating: FloatArray  # effective rating at t; before the first contest the initial rating
    tags: npt.NDArray[np.bool_]  # (n, N_TAGS)
    context: npt.NDArray[np.int8]  # CONTEXT_CODE
    solved: npt.NDArray[np.bool_]
    # Optional (``build_observations`` fills them): catalog row of each problem, and the
    # attempt's first AC time (``UNSOLVED`` if never), which allows exact ``as_of`` views.
    row: npt.NDArray[np.int64] | None = None
    solved_at: npt.NDArray[np.int64] | None = None

    def __len__(self) -> int:
        return len(self.t)

    @classmethod
    def empty(cls) -> Observations:
        return cls(
            t=np.zeros(0, dtype=np.int64),
            difficulty=np.zeros(0),
            rating=np.zeros(0),
            tags=np.zeros((0, N_TAGS), dtype=np.bool_),
            context=np.zeros(0, dtype=np.int8),
            solved=np.zeros(0, dtype=np.bool_),
        )

    def select(self, mask: npt.NDArray[np.bool_]) -> Observations:
        return Observations(
            t=self.t[mask],
            difficulty=self.difficulty[mask],
            rating=self.rating[mask],
            tags=self.tags[mask],
            context=self.context[mask],
            solved=self.solved[mask],
            row=None if self.row is None else self.row[mask],
            solved_at=None if self.solved_at is None else self.solved_at[mask],
        )

    def as_of(self, t: int) -> Observations:
        """The observations as they were at time ``t``: attempts first submitted at or before
        ``t``, solved only if the first AC was at or before ``t``.

        Attempt contexts are point-in-time by construction (``core.attempts``), so this equals
        building the attempts with ``as_of=t``; it needs ``solved_at``.
        """
        if self.solved_at is None:
            raise ValueError("as_of needs solved_at (use build_observations)")
        view = self.select(self.t <= t)
        assert view.solved_at is not None
        return replace(view, solved=view.solved_at <= t)


def build_observations[P: Hashable](
    attempts: Sequence[Attempt[P]],
    catalog: ProblemCatalog[P],
    history: RatingHistory,
    *,
    as_of: int | None = None,
) -> Observations:
    """Attempts on rated catalog problems (first submitted at or before ``as_of``).

    ``solved`` is whatever the attempts say, so for a point-in-time fit either build the
    attempts with ``build_attempts(..., as_of=T)`` or take ``.as_of(T)`` of the result (a solve
    after T must not count). Rows keep the attempts' order.
    """
    atts = [a for a in attempts if as_of is None or a.first_submit_at <= as_of]
    if not atts:
        return Observations.empty()
    rows = catalog.rows_of(a.problem for a in atts)
    known = rows >= 0
    difficulty = np.full(len(atts), np.nan)
    difficulty[known] = catalog.rating[rows[known]]
    keep = ~np.isnan(difficulty)
    t = np.array([a.first_submit_at for a in atts], dtype=np.int64)[keep]
    rating = history.ratings_at(t)
    if history.initial is not None:
        rating[np.isnan(rating)] = history.initial
    return Observations(
        t=t,
        difficulty=difficulty[keep],
        rating=rating,
        tags=catalog.tags[rows[keep]],
        context=np.array([CONTEXT_CODE[a.context] for a in atts], dtype=np.int8)[keep],
        solved=np.array([a.solved for a in atts], dtype=np.bool_)[keep],
        row=rows[keep],
        solved_at=np.array(
            [UNSOLVED if a.solved_at is None else a.solved_at for a in atts], dtype=np.int64
        )[keep],
    )


@dataclass(frozen=True, slots=True)
class SkillFit:
    """Posterior summary of one user's skills as of ``as_of``."""

    as_of: int
    rated: bool
    rating: float  # R_u(T): effective rating, or the prior mean if unrated
    g: float
    g_sigma: float
    delta: FloatArray  # (N_TAGS,) posterior mean offsets (0 for unattempted tags)
    delta_sigma: FloatArray  # (N_TAGS,) posterior sd of the offsets
    theta: FloatArray  # (N_TAGS,) R_u + g + delta
    sigma: FloatArray  # (N_TAGS,) posterior sd of theta (Laplace)
    n_obs: npt.NDArray[np.int64]  # (N_TAGS,) attempts per tag (unweighted)
    n_total: int
    params: SkillParams = field(repr=False)

    @property
    def theta_global(self) -> float:
        return self.rating + self.g

    def logit(
        self,
        difficulty: FloatArray,
        tags: npt.NDArray[np.bool_],
        context: npt.NDArray[np.int8] | int,
    ) -> FloatArray:
        """Predicted log-odds of solving problems (rows of ``tags``) now, in ``context``."""
        offset = _tag_mean(tags.astype(np.float64)) @ self.delta
        b = np.asarray(self.params.b_ctx, dtype=np.float64)[np.asarray(context, dtype=np.intp)]
        out: FloatArray = K * (self.theta_global + offset - difficulty) + b
        return out

    def p_solve(
        self,
        difficulty: FloatArray,
        tags: npt.NDArray[np.bool_],
        context: npt.NDArray[np.int8] | int,
    ) -> FloatArray:
        return sigmoid(self.logit(difficulty, tags, context))

    def as_rows(self) -> list[tuple[str, float, float, int]]:
        """``(tag, theta, sigma, n_obs)`` rows, ``_global`` first (``skill_estimates``)."""
        rows = [(GLOBAL_TAG, self.theta_global, self.g_sigma, self.n_total)]
        rows += [
            (tag, float(self.theta[i]), float(self.sigma[i]), int(self.n_obs[i]))
            for i, tag in enumerate(TAGS)
        ]
        return rows


def sigmoid(z: FloatArray) -> FloatArray:
    out: FloatArray = np.exp(-np.logaddexp(0.0, -z))
    return out


def _tag_mean(tags: FloatArray) -> FloatArray:
    """Rows scaled to average over the problem's tags (rows without tags stay zero)."""
    counts = tags.sum(axis=1, keepdims=True)
    out: FloatArray = np.divide(tags, counts, out=np.zeros_like(tags), where=counts > 0)
    return out


def fit_skill(
    obs: Observations, *, as_of: int, rating: float | None, params: SkillParams
) -> SkillFit:
    """MAP fit of one user's skills as of ``as_of`` from ``obs`` (only rows with ``t <=
    as_of`` are used). ``rating`` is R_u(T), the effective rating as of ``as_of`` (None if
    unrated)."""
    obs = obs.select(obs.t <= as_of) if len(obs) and obs.t.max() > as_of else obs
    rated = rating is not None
    r_now = float(rating) if rating is not None else params.unrated_mean

    base = _base_rating(obs, rated=rated, rating=r_now)

    b = np.asarray(params.b_ctx, dtype=np.float64)
    offset = K * (base - obs.difficulty) + b[obs.context.astype(np.intp)]
    y = obs.solved.astype(np.float64)
    if params.h_days is None:
        w = np.ones(len(obs))
    else:
        age = (as_of - obs.t).astype(np.float64) / DAY
        w = np.exp(-age / params.h_days)

    n_obs = obs.tags.sum(axis=0).astype(np.int64)
    tag_cols = np.flatnonzero(n_obs > 0) if params.use_tags else np.zeros(0, dtype=np.intp)
    global_sd = params.tau_global if rated else params.unrated_sd

    columns: list[FloatArray] = []
    prior_var: list[float] = []
    if params.use_global:
        columns.append(np.ones((len(obs), 1)))
        prior_var.append(global_sd**2)
    if len(tag_cols):
        columns.append(_tag_mean(obs.tags.astype(np.float64))[:, tag_cols])
        prior_var.extend([params.tau**2] * len(tag_cols))

    delta = np.zeros(N_TAGS)
    delta_sd = np.full(N_TAGS, params.tau if params.use_tags else 0.0)
    g = 0.0
    g_sd = global_sd if params.use_global else 0.0
    cov_g_delta = np.zeros(N_TAGS)

    if prior_var:
        a = K * np.hstack(columns)
        x, cov = _newton(a, offset, y, w, 1.0 / np.asarray(prior_var))
        sd = np.sqrt(np.diag(cov))
        j = 0
        if params.use_global:
            g, g_sd = float(x[0]), float(sd[0])
            j = 1
        delta[tag_cols] = x[j:]
        delta_sd[tag_cols] = sd[j:]
        if params.use_global and len(tag_cols):
            cov_g_delta[tag_cols] = cov[0, j:]

    theta = r_now + g + delta
    sigma = np.sqrt(np.maximum(g_sd**2 + delta_sd**2 + 2.0 * cov_g_delta, 0.0))
    return SkillFit(
        as_of=as_of,
        rated=rated,
        rating=r_now,
        g=g,
        g_sigma=g_sd,
        delta=delta,
        delta_sigma=delta_sd,
        theta=theta,
        sigma=sigma,
        n_obs=n_obs,
        n_total=len(obs),
        params=params,
    )


def _base_rating(obs: Observations, *, rated: bool, rating: float) -> FloatArray:
    """Base rating B_u(s) of each observation: the rating then (``build_observations``; the
    current ``rating`` where unknown); for users unrated as of T, ``rating`` (the prior mean)."""
    if rated:
        out: FloatArray = np.where(np.isnan(obs.rating), rating, obs.rating)
        return out
    return np.full(len(obs), rating)


def expected_solve(fit: SkillFit, obs: Observations, *, use_tags: bool = False) -> FloatArray:
    """In-sample P(solve) of each observation (an attempt already made) under ``fit``.

    Each attempt is judged at its own time and context, exactly as in the fit: base rating then
    (``B_u(s)``) + the global offset ``g`` + the context bias, against the problem rating. With
    ``use_tags`` the attempt's mean tag offset is added too; without it (the default) the
    prediction is what the user's *overall* level implies, so comparing observed solves with it
    shows where tags or difficulty bands deviate from that level (the dashboard's "vs expected"
    heatmap). ``obs`` should be the observations the fit used (``t <= fit.as_of``).
    """
    if len(obs) == 0:
        return np.zeros(0)
    base = _base_rating(obs, rated=fit.rated, rating=fit.rating)
    offset = _tag_mean(obs.tags.astype(np.float64)) @ fit.delta if use_tags else 0.0
    b = np.asarray(fit.params.b_ctx, dtype=np.float64)[obs.context.astype(np.intp)]
    return sigmoid(K * (base + fit.g + offset - obs.difficulty) + b)


def _objective(
    x: FloatArray, a: FloatArray, offset: FloatArray, y: FloatArray, w: FloatArray, prec: FloatArray
) -> float:
    z = offset + a @ x
    # -log p(y | z) = log(1 + e^z) - y z
    nll = float(w @ (np.logaddexp(0.0, z) - y * z))
    return nll + 0.5 * float(prec @ (x * x))


def _newton(
    a: FloatArray, offset: FloatArray, y: FloatArray, w: FloatArray, prec: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Minimise the (strictly convex) weighted logistic loss + Gaussian prior.

    Returns the MAP and the inverse Hessian there (Laplace covariance).
    """
    x = np.zeros(a.shape[1])
    f = _objective(x, a, offset, y, w, prec)
    hess = np.diag(prec)
    for _ in range(_MAX_NEWTON_STEPS):
        p = sigmoid(offset + a @ x)
        grad = a.T @ (w * (p - y)) + prec * x
        hess = (a.T * (w * p * (1.0 - p))) @ a + np.diag(prec)
        step = np.linalg.solve(hess, grad)
        t = 1.0
        while True:  # backtracking: Newton can overshoot on near-separable data
            x_new = x - t * step
            f_new = _objective(x_new, a, offset, y, w, prec)
            if f_new <= f + 1e-12 or t < 1e-6:
                break
            t *= 0.5
        moved = float(np.max(np.abs(x_new - x))) if len(x) else 0.0
        x, f = x_new, f_new
        if moved < _TOL:
            break
    p = sigmoid(offset + a @ x)
    hess = (a.T * (w * p * (1.0 - p))) @ a + np.diag(prec)
    return x, np.linalg.inv(hess)
