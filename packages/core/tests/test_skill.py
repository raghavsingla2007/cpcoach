"""core.skill: parameter recovery on simulated users, shrinkage, recency, determinism, speed."""

from __future__ import annotations

import time

import numpy as np
import pytest

from cpcoach_core.attempts import Attempt, AttemptContext
from cpcoach_core.problems import N_TAGS, TAG_INDEX, ProblemCatalog, ProblemRecord
from cpcoach_core.rating_history import RatingChangeRecord, RatingHistory
from cpcoach_core.skill import (
    CONTEXT_CODE,
    DAY,
    GLOBAL_TAG,
    K,
    Observations,
    SkillParams,
    build_observations,
    expected_solve,
    fit_skill,
    sigmoid,
)

T = 1_780_000_000
DP, GREEDY, MATH, GRAPHS = (TAG_INDEX[t] for t in ("dp", "greedy", "math", "graphs"))


def simulate(
    rng: np.random.Generator,
    *,
    n: int,
    rating: float,
    g: float,
    delta: dict[int, float],
    tags_used: tuple[int, ...] = (DP, GREEDY, MATH, GRAPHS),
    span_days: float = 700.0,
) -> Observations:
    """Attempts drawn from the model itself (no recency, contest context, b = 0)."""
    tags = np.zeros((n, N_TAGS), dtype=np.bool_)
    for i in range(n):
        k = rng.integers(1, min(2, len(tags_used)) + 1)
        tags[i, rng.choice(tags_used, size=k, replace=False)] = True
    d = rating + rng.normal(0, 300, n)
    true_delta = np.zeros(N_TAGS)
    for j, v in delta.items():
        true_delta[j] = v
    mean_delta = (tags * true_delta).sum(1) / tags.sum(1)
    p = sigmoid(K * (rating + g + mean_delta - d))
    return Observations(
        t=(T - rng.uniform(0, span_days, n) * DAY).astype(np.int64),
        difficulty=d,
        rating=np.full(n, rating),
        tags=tags,
        context=np.zeros(n, dtype=np.int8),
        solved=rng.random(n) < p,
    )


FLAT = SkillParams(tau=300.0, h_days=None, tau_global=300.0)


def test_parameter_recovery_on_a_simulated_user() -> None:
    rng = np.random.default_rng(0)
    truth = {DP: -200.0, GREEDY: 150.0, MATH: 0.0, GRAPHS: 80.0}
    obs = simulate(rng, n=6000, rating=1700, g=60.0, delta=truth)
    fit = fit_skill(obs, as_of=T, rating=1700, params=FLAT)
    assert fit.rated and fit.rating == 1700
    assert abs(fit.g - 60.0) < 3 * fit.g_sigma + 5
    for j, v in truth.items():
        assert abs(fit.delta[j] - v) < 3 * fit.delta_sigma[j] + 5, (j, fit.delta[j], v)
        assert fit.theta[j] == pytest.approx(1700 + fit.g + fit.delta[j])
    assert fit.delta[DP] < fit.delta[MATH] < fit.delta[GREEDY]  # the ordering is clear
    assert fit.n_total == 6000
    assert fit.n_obs[DP] == int(obs.tags[:, DP].sum())


def test_laplace_sigma_is_calibrated_across_simulated_users() -> None:
    """z = (theta - true theta) / sigma should look standard normal over many users.

    (g and the deltas trade off along a ridge, so calibration is checked on the identified
    quantity theta = R + g + delta, which is what the API reports.)"""
    rng = np.random.default_rng(1)
    z: list[float] = []
    for _ in range(150):
        truth = {j: float(rng.normal(0, 150)) for j in (DP, GREEDY, MATH, GRAPHS)}
        r = float(rng.uniform(1000, 2500))
        g = float(rng.normal(0, 100))
        obs = simulate(rng, n=800, rating=r, g=g, delta=truth)
        fit = fit_skill(obs, as_of=T, rating=r, params=FLAT)
        z += [(fit.theta[j] - (r + g + v)) / fit.sigma[j] for j, v in truth.items()]
    zs = np.array(z)
    assert abs(zs.mean()) < 0.2
    assert 0.8 < zs.std() < 1.25
    assert np.mean(np.abs(zs) < 1.96) > 0.9


def test_shrinkage_keeps_rarely_attempted_tags_near_the_global_skill() -> None:
    rng = np.random.default_rng(2)
    params = SkillParams(tau=100.0, h_days=None)
    # Plenty of dp (weak) and math (neutral) attempts; with only one tag, a weak tag and a
    # low global skill would be indistinguishable.
    many = simulate(rng, n=3000, rating=1500, g=0.0, delta={DP: -250.0}, tags_used=(DP, MATH))
    few = simulate(rng, n=3, rating=1500, g=0.0, delta={GREEDY: -250.0}, tags_used=(GREEDY,))
    few = Observations(  # three failures on hard-ish greedy problems
        t=few.t,
        difficulty=np.full(3, 1600.0),
        rating=few.rating,
        tags=few.tags,
        context=few.context,
        solved=np.zeros(3, dtype=np.bool_),
    )
    obs = Observations(
        t=np.concatenate([many.t, few.t]),
        difficulty=np.concatenate([many.difficulty, few.difficulty]),
        rating=np.concatenate([many.rating, few.rating]),
        tags=np.vstack([many.tags, few.tags]),
        context=np.concatenate([many.context, few.context]),
        solved=np.concatenate([many.solved, few.solved]),
    )
    fit = fit_skill(obs, as_of=T, rating=1500, params=params)
    assert fit.theta[DP] < fit.theta[MATH] - 150  # lots of evidence: far from the prior
    assert fit.theta[DP] < 1500 - 150
    assert fit.sigma[DP] < 40
    assert -60 < fit.delta[GREEDY] < 0  # 3 failures: pulled down only a little
    assert fit.delta_sigma[GREEDY] > 0.85 * params.tau
    # Never attempted: exactly the prior.
    assert fit.delta[GRAPHS] == 0.0
    assert fit.delta_sigma[GRAPHS] == params.tau
    assert fit.n_obs[GRAPHS] == 0
    assert fit.sigma[GRAPHS] > fit.sigma[DP]


def test_shrinkage_grows_with_smaller_tau() -> None:
    rng = np.random.default_rng(3)
    obs = simulate(rng, n=60, rating=1500, g=0.0, delta={DP: -300.0}, tags_used=(DP, MATH))
    loose = fit_skill(obs, as_of=T, rating=1500, params=SkillParams(tau=400, h_days=None))
    tight = fit_skill(obs, as_of=T, rating=1500, params=SkillParams(tau=30, h_days=None))
    assert abs(tight.delta[DP]) < abs(loose.delta[DP])
    assert tight.delta_sigma[DP] < loose.delta_sigma[DP]


def test_recency_weighting_tracks_current_form() -> None:
    """Failed dp long ago, solves dp recently: recency weighting trusts the recent attempts."""
    n = 200
    old_t = np.full(n, T - 600 * DAY)
    new_t = np.full(n, T - 10 * DAY)
    tags = np.zeros((2 * n, N_TAGS), dtype=np.bool_)
    tags[:, DP] = True
    tags[: n // 2, MATH] = True
    tags[n : n + n // 2, MATH] = True
    obs = Observations(
        t=np.concatenate([old_t, new_t]).astype(np.int64),
        difficulty=np.full(2 * n, 1600.0),
        rating=np.full(2 * n, 1600.0),
        tags=tags,
        context=np.zeros(2 * n, dtype=np.int8),
        solved=np.concatenate([np.zeros(n, bool), np.ones(n, bool)]),
    )
    flat = fit_skill(obs, as_of=T, rating=1600, params=SkillParams(h_days=None))
    recent = fit_skill(obs, as_of=T, rating=1600, params=SkillParams(h_days=60))
    assert recent.theta_global > flat.theta_global + 100


def test_unrated_user_rating_is_estimated_from_solves() -> None:
    rng = np.random.default_rng(4)
    obs = simulate(rng, n=400, rating=1200, g=400.0, delta={})  # really ~1600
    fit = fit_skill(obs, as_of=T, rating=None, params=SkillParams(h_days=None))
    assert not fit.rated and fit.rating == 1200
    assert 1450 < fit.theta_global < 1750
    nothing = fit_skill(Observations.empty(), as_of=T, rating=None, params=SkillParams())
    assert nothing.theta_global == 1200 and nothing.g_sigma == SkillParams().unrated_sd


def test_variants_rating_only_and_global_only() -> None:
    rng = np.random.default_rng(5)
    obs = simulate(rng, n=500, rating=1800, g=100.0, delta={DP: -200.0})
    elo = fit_skill(obs, as_of=T, rating=1800, params=SkillParams(use_tags=False, use_global=False))
    assert elo.g == 0 and not elo.delta.any() and elo.theta_global == 1800
    assert np.allclose(elo.theta, 1800)
    glob = fit_skill(obs, as_of=T, rating=1800, params=SkillParams(use_tags=False))
    assert glob.g > 30 and not glob.delta.any()


def test_prediction_uses_tag_mean_and_context_bias() -> None:
    rng = np.random.default_rng(6)
    params = SkillParams(b_ctx=(0.0, 0.5, 0.25, 0.75), h_days=None)
    obs = simulate(rng, n=1500, rating=1500, g=0.0, delta={DP: -200.0, GREEDY: 200.0})
    fit = fit_skill(obs, as_of=T, rating=1500, params=params)
    tags = np.zeros((2, N_TAGS), dtype=np.bool_)
    tags[0, [DP, GREEDY]] = True  # mean of the two offsets
    logits = fit.logit(np.array([1500.0, 1500.0]), tags, CONTEXT_CODE[AttemptContext.PRACTICE])
    expected0 = K * (fit.theta_global + (fit.delta[DP] + fit.delta[GREEDY]) / 2 - 1500) + 0.5
    assert logits[0] == pytest.approx(expected0)
    assert logits[1] == pytest.approx(K * (fit.theta_global - 1500) + 0.5)  # no tags: global
    p = fit.p_solve(np.array([1500.0]), tags[:1], np.array([0], dtype=np.int8))
    assert p[0] == pytest.approx(float(sigmoid(np.array([expected0 - 0.5]))[0]))


def test_expected_solve_with_tags_matches_the_fitted_prediction() -> None:
    rng = np.random.default_rng(16)
    params = SkillParams(b_ctx=(0.0, 0.5, 0.25, 0.75), h_days=None)
    obs = simulate(rng, n=800, rating=1500, g=50.0, delta={DP: -200.0})
    obs = Observations(  # mixed contexts, rating constant (so B_u(s) = R_u(T))
        t=obs.t,
        difficulty=obs.difficulty,
        rating=obs.rating,
        tags=obs.tags,
        context=rng.integers(0, 4, len(obs)).astype(np.int8),
        solved=obs.solved,
    )
    fit = fit_skill(obs, as_of=T, rating=1500, params=params)
    got = expected_solve(fit, obs, use_tags=True)
    assert np.allclose(got, fit.p_solve(obs.difficulty, obs.tags, obs.context))
    # Without the tag offsets: the overall level only.
    no_tags = expected_solve(fit, obs)
    want = sigmoid(K * (fit.theta_global - obs.difficulty) + np.asarray(params.b_ctx)[obs.context])
    assert np.allclose(no_tags, want)
    assert len(expected_solve(fit, Observations.empty())) == 0


def test_expected_solve_shows_a_weak_tag_only_without_tag_offsets() -> None:
    rng = np.random.default_rng(17)
    obs = simulate(rng, n=4000, rating=1600, g=0.0, delta={DP: -250.0}, tags_used=(DP, MATH))
    fit = fit_skill(obs, as_of=T, rating=1600, params=SkillParams(tau=300.0, h_days=None))
    dp = obs.tags[:, DP] & ~obs.tags[:, MATH]
    observed = obs.solved[dp].mean()
    overall = expected_solve(fit, obs)[dp].mean()
    per_tag = expected_solve(fit, obs, use_tags=True)[dp].mean()
    assert observed < overall - 0.1  # dp is clearly below what the overall level implies
    assert abs(observed - per_tag) < 0.03  # the tag offset explains it away (in-sample)


def test_expected_solve_judges_each_attempt_at_the_rating_it_had() -> None:
    tags = np.zeros((2, N_TAGS), dtype=np.bool_)
    obs = Observations(
        t=np.array([T - 400 * DAY, T - DAY], dtype=np.int64),
        difficulty=np.array([1500.0, 1500.0]),
        rating=np.array([1200.0, np.nan]),  # then 1200; unknown -> the current rating
        tags=tags,
        context=np.zeros(2, dtype=np.int8),
        solved=np.array([True, True]),
    )
    fit = fit_skill(obs, as_of=T, rating=1800, params=SkillParams(h_days=None))
    p = expected_solve(fit, obs)
    assert p[0] == pytest.approx(float(sigmoid(np.array([K * (1200 + fit.g - 1500)]))[0]))
    assert p[1] == pytest.approx(float(sigmoid(np.array([K * (1800 + fit.g - 1500)]))[0]))
    unrated = fit_skill(obs, as_of=T, rating=None, params=SkillParams(h_days=None))
    q = expected_solve(unrated, obs)
    assert np.allclose(q, sigmoid(K * (1200 + unrated.g - obs.difficulty)))


def test_fit_ignores_observations_after_as_of() -> None:
    rng = np.random.default_rng(7)
    obs = simulate(rng, n=300, rating=1500, g=0.0, delta={DP: -100.0})
    cut = int(np.median(obs.t))
    a = fit_skill(obs, as_of=cut, rating=1500, params=SkillParams())
    b = fit_skill(obs.select(obs.t <= cut), as_of=cut, rating=1500, params=SkillParams())
    assert np.array_equal(a.theta, b.theta) and a.n_total == b.n_total


def test_fit_is_deterministic() -> None:
    obs = simulate(np.random.default_rng(8), n=1000, rating=1900, g=0.0, delta={DP: 50.0})
    a = fit_skill(obs, as_of=T, rating=1900, params=SkillParams())
    b = fit_skill(obs, as_of=T, rating=1900, params=SkillParams())
    assert np.array_equal(a.theta, b.theta) and np.array_equal(a.sigma, b.sigma)
    assert a.as_rows() == b.as_rows()
    assert a.as_rows()[0][0] == GLOBAL_TAG and len(a.as_rows()) == N_TAGS + 1


def test_fit_is_fast() -> None:
    rng = np.random.default_rng(9)
    tags_used = tuple(range(N_TAGS))
    obs = simulate(rng, n=3000, rating=1600, g=0.0, delta={}, tags_used=tags_used)
    fit_skill(obs, as_of=T, rating=1600, params=SkillParams())  # warm-up
    t0 = time.perf_counter()
    for _ in range(20):
        fit_skill(obs, as_of=T, rating=1600, params=SkillParams())
    per_fit = (time.perf_counter() - t0) / 20
    assert per_fit < 0.05, f"{per_fit * 1000:.1f} ms per fit"


def test_params_round_trip() -> None:
    p = SkillParams(tau=90.0, h_days=None, b_ctx=(0.1, 0.2, 0.3, 0.4), tau_global=120.0)
    d = p.to_dict()
    assert d["b_ctx"] == {"contest": 0.1, "practice": 0.2, "virtual": 0.3, "upsolve": 0.4}
    assert SkillParams.from_dict(d) == p
    with pytest.raises(ValueError):
        SkillParams.from_dict({"b_ctx": [0.0]})


def test_build_observations_point_in_time() -> None:
    catalog = ProblemCatalog.build(
        [
            ProblemRecord("1A", 1, "A", 800, ["math", "*special"], "Round (Div. 2)", 0),
            ProblemRecord("1B", 1, "B", None, ["dp"], "Round (Div. 2)", 0),  # unrated
            ProblemRecord("2A", 2, "A", 1500, ["dp", "greedy"], "Round (Div. 1)", 0),
        ]
    )
    history = RatingHistory.build(
        [
            RatingChangeRecord(1, T - 50 * DAY, 0, 400),  # new account: +900 hidden
            RatingChangeRecord(2, T - 10 * DAY, 400, 900),  # +550 hidden
        ]
    )

    def att(problem: str, t: int, solved: bool, ctx: AttemptContext) -> Attempt[str]:
        return Attempt(problem, ctx, 1, t, t if solved else None, 0, 1)

    attempts = [
        att("1A", T - 60 * DAY, True, AttemptContext.CONTEST),  # before the first contest
        att("1B", T - 40 * DAY, True, AttemptContext.PRACTICE),  # unrated: dropped
        att("2A", T - 20 * DAY, False, AttemptContext.UPSOLVE),
        att("9Z", T - 5 * DAY, True, AttemptContext.PRACTICE),  # not in catalog: dropped
        att("2A", T + 5 * DAY, True, AttemptContext.PRACTICE),  # after as_of: dropped
    ]
    obs = build_observations(attempts, catalog, history, as_of=T)
    assert len(obs) == 2
    assert obs.difficulty.tolist() == [800.0, 1500.0]
    assert obs.rating.tolist() == [1400.0, 1300.0]  # initial; 400 + 900
    assert obs.solved.tolist() == [True, False]
    assert obs.context.tolist() == [0, 3]
    assert obs.tags[0, TAG_INDEX["math"]] and obs.tags[0].sum() == 1  # *special ignored
    assert obs.tags[1, [DP, GREEDY]].all()
    assert obs.row is not None and obs.row.tolist() == [0, 2]
    assert len(build_observations([], catalog, history)) == 0


def test_as_of_view_equals_observations_built_as_of() -> None:
    catalog = ProblemCatalog.build(
        [ProblemRecord(f"{i}A", i, "A", 800 + 100 * i, ["dp"], None, None) for i in range(5)]
    )
    history = RatingHistory.build([RatingChangeRecord(1, T - 30 * DAY, 1500, 1600)])
    attempts = [  # solved later than the cut, unsolved, solved before the cut, after the cut
        Attempt("0A", AttemptContext.PRACTICE, 0, T - 40 * DAY, T + DAY, 2, 3),
        Attempt("1A", AttemptContext.CONTEST, 1, T - 31 * DAY, None, 1, 1),
        Attempt("2A", AttemptContext.UPSOLVE, 2, T - 20 * DAY, T - 19 * DAY, 0, 1),
        Attempt("3A", AttemptContext.PRACTICE, 3, T + 2 * DAY, T + 2 * DAY, 0, 1),
    ]
    full = build_observations(attempts, catalog, history)
    view = full.as_of(T)
    cut = [
        Attempt(
            a.problem,
            a.context,
            a.contest_id,
            a.first_submit_at,
            a.solved_at if a.solved_at is not None and a.solved_at <= T else None,
            a.n_wrong_before_ac,
            a.n_submissions,
        )
        for a in attempts
        if a.first_submit_at <= T
    ]
    direct = build_observations(cut, catalog, history)
    for name in ("t", "difficulty", "rating", "tags", "context", "solved", "row"):
        assert np.array_equal(getattr(view, name), getattr(direct, name)), name
    assert view.solved.tolist() == [False, False, True]
    with pytest.raises(ValueError):
        Observations.empty().as_of(T)
