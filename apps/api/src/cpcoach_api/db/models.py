"""SQLAlchemy 2.0 typed models: the trimmed data model of PLAN.md §3.

Schema changes go through Alembic migrations (``apps/api/migrations``); these models must stay
in sync with them (``test_models_match_migrations`` checks it).

Deviations from the PLAN table, all forced by Codeforces data:

* ``submissions`` is keyed by ``(handle_id, id)``, not the CF id alone: a team submission
  appears in every member's ``user.status``, and two members may both be synced.
* ``problems.in_problemset`` separates the ``problemset.problems`` catalog from problems known
  only from a user's submissions (gym and some special rounds), which still need a row for
  ``submissions.problem_id``. Problems without a contest id (``acmsguru``) are not stored.
* ``contests``/``problems`` carry ``updated_at`` (catalog freshness, refreshed when > 24 h old).
* ``rating_changes.contest_id`` and ``problems.contest_id`` have no foreign key: rows can
  arrive before the catalog refresh that lists their contest (and gym contests never do).
* ``llm_summaries`` (stretch, tasks 35-36) is not created yet.
* ``recommendation_lists`` (migration 0002): a sync *supersedes* today's lists
  (``superseded_at``) instead of deleting them, so every list that was shown counts towards the
  online hit rate; only one active list per (handle, date, strategy, model version).
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, ClassVar

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Double,
    ForeignKey,
    Identity,
    Index,
    Integer,
    MetaData,
    SmallInteger,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, CITEXT, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# Deterministic constraint names, so migrations can refer to them.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

ATTEMPT_CONTEXTS = ("contest", "practice", "virtual", "upsolve")
STRATEGIES = ("ltr", "baseline")
FALLBACK_REASONS = ("cold_start", "gate_failed")

TZ = DateTime(timezone=True)


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)
    type_annotation_map: ClassVar[dict[Any, Any]] = {datetime: TZ}


# --------------------------------------------------------------------------- catalog
class Contest(Base):
    __tablename__ = "contests"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)  # CF id
    name: Mapped[str] = mapped_column(Text)
    division: Mapped[str | None] = mapped_column(Text)  # parsed from the name, e.g. "div2"
    phase: Mapped[str] = mapped_column(Text)
    start_time: Mapped[datetime | None]
    duration_s: Mapped[int] = mapped_column(Integer)
    is_rated: Mapped[bool | None] = mapped_column(Boolean)  # null until known
    updated_at: Mapped[datetime] = mapped_column(server_default=func.now())

    __table_args__ = (Index("ix_contests_phase_start_time", "phase", "start_time"),)


class Problem(Base):
    __tablename__ = "problems"

    id: Mapped[int] = mapped_column(Integer, Identity(), primary_key=True)
    contest_id: Mapped[int] = mapped_column(Integer)
    index: Mapped[str] = mapped_column(Text)
    name: Mapped[str] = mapped_column(Text)
    rating: Mapped[int | None] = mapped_column(Integer)
    solved_count: Mapped[int | None] = mapped_column(Integer)
    in_problemset: Mapped[bool] = mapped_column(Boolean, server_default="false")
    updated_at: Mapped[datetime] = mapped_column(server_default=func.now())

    tags: Mapped[list[ProblemTag]] = relationship(
        back_populates="problem", cascade="all, delete-orphan", passive_deletes=True
    )

    __table_args__ = (
        UniqueConstraint("contest_id", "index"),
        Index("ix_problems_rating", "rating"),
    )


class ProblemTag(Base):
    __tablename__ = "problem_tags"

    problem_id: Mapped[int] = mapped_column(
        ForeignKey("problems.id", ondelete="CASCADE"), primary_key=True
    )
    tag: Mapped[str] = mapped_column(Text, primary_key=True)

    problem: Mapped[Problem] = relationship(back_populates="tags")

    __table_args__ = (Index("ix_problem_tags_tag", "tag"),)


# --------------------------------------------------------------------------- handles
class CFHandle(Base):
    __tablename__ = "cf_handles"

    id: Mapped[int] = mapped_column(Integer, Identity(), primary_key=True)
    handle: Mapped[str] = mapped_column(CITEXT, unique=True)
    rating: Mapped[int | None] = mapped_column(Integer)
    max_rating: Mapped[int | None] = mapped_column(Integer)
    rank: Mapped[str | None] = mapped_column(Text)
    contest_count: Mapped[int] = mapped_column(Integer, server_default="0")
    # Watermark: newest CF submission id stored; incremental syncs page back to it.
    last_submission_id: Mapped[int | None] = mapped_column(BigInteger)
    last_synced_at: Mapped[datetime | None]
    last_viewed_at: Mapped[datetime | None]  # drives the nightly refresh
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())

    __table_args__ = (Index("ix_cf_handles_last_viewed_at", "last_viewed_at"),)


class Submission(Base):
    __tablename__ = "submissions"

    handle_id: Mapped[int] = mapped_column(
        ForeignKey("cf_handles.id", ondelete="CASCADE"), primary_key=True
    )
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)  # CF id
    problem_id: Mapped[int] = mapped_column(ForeignKey("problems.id"))
    contest_id: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime]
    relative_time_s: Mapped[int] = mapped_column(BigInteger)
    participant_type: Mapped[str] = mapped_column(Text)
    verdict: Mapped[str | None] = mapped_column(Text)  # null while in queue
    language: Mapped[str] = mapped_column(Text)
    passed_tests: Mapped[int] = mapped_column(Integer, server_default="0")

    __table_args__ = (
        Index("ix_submissions_handle_id_created_at", "handle_id", "created_at"),
        Index("ix_submissions_handle_id_problem_id", "handle_id", "problem_id"),
    )


class Attempt(Base):
    """One (handle, problem, context) group of submissions; derived by ``core.attempts``."""

    __tablename__ = "attempts"

    handle_id: Mapped[int] = mapped_column(
        ForeignKey("cf_handles.id", ondelete="CASCADE"), primary_key=True
    )
    problem_id: Mapped[int] = mapped_column(ForeignKey("problems.id"), primary_key=True)
    context: Mapped[str] = mapped_column(Text, primary_key=True)
    first_submit_at: Mapped[datetime]
    solved_at: Mapped[datetime | None]
    n_wrong_before_ac: Mapped[int] = mapped_column(Integer, server_default="0")

    __table_args__ = (CheckConstraint(_in("context", ATTEMPT_CONTEXTS), name="context"),)


class RatingChange(Base):
    __tablename__ = "rating_changes"

    handle_id: Mapped[int] = mapped_column(
        ForeignKey("cf_handles.id", ondelete="CASCADE"), primary_key=True
    )
    contest_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    rank: Mapped[int] = mapped_column(Integer)
    old_rating: Mapped[int] = mapped_column(Integer)
    new_rating: Mapped[int] = mapped_column(Integer)
    rated_at: Mapped[datetime]


# --------------------------------------------------------------------------- derived / cached
class SkillEstimate(Base):
    __tablename__ = "skill_estimates"

    handle_id: Mapped[int] = mapped_column(
        ForeignKey("cf_handles.id", ondelete="CASCADE"), primary_key=True
    )
    tag: Mapped[str] = mapped_column(Text, primary_key=True)  # '_global' = overall
    theta: Mapped[float] = mapped_column(Double)
    sigma: Mapped[float] = mapped_column(Double)
    # Posterior sd of the tag's offset from the global skill (0 for '_global'; migration 0002).
    delta_sigma: Mapped[float | None] = mapped_column(Double)
    n_obs: Mapped[int] = mapped_column(Integer)
    model_version: Mapped[str] = mapped_column(Text)
    computed_at: Mapped[datetime] = mapped_column(server_default=func.now())


class RecommendationList(Base):
    __tablename__ = "recommendation_lists"

    id: Mapped[int] = mapped_column(Integer, Identity(), primary_key=True)
    handle_id: Mapped[int] = mapped_column(ForeignKey("cf_handles.id", ondelete="CASCADE"))
    for_date: Mapped[date] = mapped_column(Date)
    strategy: Mapped[str] = mapped_column(Text)
    model_version: Mapped[str] = mapped_column(Text)
    generated_at: Mapped[datetime] = mapped_column(server_default=func.now())
    superseded_at: Mapped[datetime | None]
    fallback_reason: Mapped[str | None] = mapped_column(Text)

    items: Mapped[list[RecommendationItem]] = relationship(
        back_populates="list", cascade="all, delete-orphan", passive_deletes=True
    )

    __table_args__ = (
        Index(
            "uq_recommendation_lists_active",
            "handle_id",
            "for_date",
            "strategy",
            "model_version",
            unique=True,
            postgresql_where=text("superseded_at IS NULL"),
        ),
        CheckConstraint(_in("strategy", STRATEGIES), name="strategy"),
        CheckConstraint(_in("fallback_reason", FALLBACK_REASONS), name="fallback_reason"),
    )


class RecommendationItem(Base):
    __tablename__ = "recommendation_items"

    list_id: Mapped[int] = mapped_column(
        ForeignKey("recommendation_lists.id", ondelete="CASCADE"), primary_key=True
    )
    rank: Mapped[int] = mapped_column(SmallInteger, primary_key=True, autoincrement=False)
    problem_id: Mapped[int] = mapped_column(ForeignKey("problems.id"), index=True)
    score: Mapped[float] = mapped_column(Double)
    reasons: Mapped[list[Any]] = mapped_column(JSONB, server_default="[]")
    solved_at: Mapped[datetime | None]

    list: Mapped[RecommendationList] = relationship(back_populates="items")


class ContestPool(Base):
    """Cached ``contest.ratingChanges`` participant pool (finished contests never change)."""

    __tablename__ = "contest_pools"

    contest_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    division: Mapped[str | None] = mapped_column(Text)
    old_ratings: Mapped[list[int]] = mapped_column(ARRAY(Integer))
    fetched_at: Mapped[datetime] = mapped_column(server_default=func.now())
