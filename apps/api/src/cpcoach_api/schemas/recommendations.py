"""Response models: skills, recommendations, model card (PLAN.md §6, task 28)."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field

Strategy = Literal["ltr", "baseline"]
FallbackReason = Literal["gate_failed", "cold_start"]


# --------------------------------------------------------------------------- skills
class TagSkill(BaseModel):
    tag: str
    theta: float = Field(description="Skill estimate on the problem-rating scale.")
    sigma: float = Field(
        description="Posterior sd of theta (Laplace). Mostly the shared uncertainty of the "
        "overall level, so it is similar for every tag."
    )
    n_obs: int = Field(description="Attempts on rated problems with this tag.")
    delta: float = Field(description="theta - the global skill (negative = weaker).")
    delta_sigma: float | None = Field(
        description="Posterior sd of delta: use it to judge whether a tag is really weaker."
    )


class Skills(BaseModel):
    handle: str
    model_version: str
    computed_at: datetime
    rating: int | None = Field(description="Current Codeforces rating (null if unrated).")
    global_skill: TagSkill = Field(description="The `_global` skill (rating + global offset).")
    tags: list[TagSkill] = Field(description="Every algorithm tag, weakest (lowest delta) first.")


# --------------------------------------------------------------------------- recommendations
class Reason(BaseModel):
    kind: str = Field(
        description="upsolve | weak_tag | recent_contest | retry | stale_tag | stretch | "
        "consolidate | level | solve_chance"
    )
    text: str
    data: dict[str, float | int | str] = Field(default_factory=dict)


class RecommendedProblem(BaseModel):
    rank: int
    contest_id: int
    index: str
    name: str
    rating: int | None
    tags: list[str]
    url: str
    score: float = Field(description="Ranker score (LTR) or B2 heuristic score (baseline).")
    est_solve_chance: float | None = Field(description="Skill-model P(solve), 0-1.")
    is_upsolve: bool
    reasons: list[Reason]
    solved_at: datetime | None = Field(description="Set once a later sync sees a solve.")


class Recommendations(BaseModel):
    handle: str
    for_date: date = Field(description="UTC date the list is for.")
    requested_strategy: Strategy
    strategy: Strategy = Field(description="The strategy actually served.")
    fallback_reason: FallbackReason | None = Field(
        description="Why `baseline` was served for an `ltr` request (null otherwise)."
    )
    model_version: str
    generated_at: datetime
    cached: bool = Field(description="True if this list was stored earlier today.")
    items: list[RecommendedProblem]


# --------------------------------------------------------------------------- model card
class Estimate(BaseModel):
    mean: float
    lo: float
    hi: float


class MethodMetrics(BaseModel):
    ndcg: Estimate
    recall: Estimate


class ViewMetrics(BaseModel):
    queries: int
    methods: dict[str, MethodMetrics]
    differences: dict[str, MethodMetrics]
    candidate_recall: Estimate


class Gate(BaseModel):
    rule: str
    passed: bool
    ltr_ndcg: Estimate
    b2_ndcg: Estimate
    difference: Estimate


class SplitWindow(BaseModel):
    start: str
    end: str


class OnlineHitRate(BaseModel):
    strategy: Strategy
    lists: int
    handles: int
    items: int
    hits: int
    hit_rate: float | None = Field(description="hits / items (null if no items yet).")


class ModelCard(BaseModel):
    model_version: str
    gate_passed: bool
    default_strategy: Strategy
    snapshot: str
    crawl_date: str
    git_sha: str | None = Field(description="Commit the bundle was exported from.")
    created_at: str
    splits: dict[str, SplitWindow]
    k: int
    test_metrics: dict[str, ViewMetrics] = Field(
        description="Keyed by view: `all` queries and `with_positive` (>= 1 positive candidate)."
    )
    headline_pair: str
    gate: Gate
    skill_model_test: dict[str, float] | None
    n_features: int
    online_hit_window_days: int
    online: list[OnlineHitRate] = Field(
        description="Recommended problems solved within the window (lists >= window old; small "
        "n, logged usage only)."
    )
