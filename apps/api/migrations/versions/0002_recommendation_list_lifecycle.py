"""Recommendation list lifecycle (task 28): superseded lists and the served fallback.

* ``recommendation_lists.superseded_at``: a sync *supersedes* today's lists instead of deleting
  them, so lists that were actually shown keep counting towards the online hit rate. Only one
  active (not superseded) list may exist per (handle, date, strategy, model version): the
  unique constraint becomes a partial unique index.
* ``recommendation_lists.fallback_reason``: why a baseline list was served instead of the
  ranker (``cold_start``); null otherwise.
* ``skill_estimates.delta_sigma``: posterior sd of the tag's *offset* from the global skill
  (what tells tags apart; ``sigma`` is dominated by the shared uncertainty of the overall level).

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-07 14:00:00+00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "recommendation_lists",
        sa.Column("superseded_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column("recommendation_lists", sa.Column("fallback_reason", sa.Text(), nullable=True))
    op.add_column("skill_estimates", sa.Column("delta_sigma", sa.Double(), nullable=True))
    op.create_check_constraint(
        op.f("ck_recommendation_lists_fallback_reason"),
        "recommendation_lists",
        "fallback_reason IN ('cold_start', 'gate_failed')",
    )
    op.drop_constraint(
        op.f("uq_recommendation_lists_handle_id_for_date_strategy_model_version"),
        "recommendation_lists",
        type_="unique",
    )
    op.create_index(
        "uq_recommendation_lists_active",
        "recommendation_lists",
        ["handle_id", "for_date", "strategy", "model_version"],
        unique=True,
        postgresql_where=sa.text("superseded_at IS NULL"),
    )
    op.create_index(
        op.f("ix_recommendation_items_problem_id"), "recommendation_items", ["problem_id"]
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_recommendation_items_problem_id"), table_name="recommendation_items")
    op.drop_index("uq_recommendation_lists_active", table_name="recommendation_lists")
    op.execute("DELETE FROM recommendation_lists WHERE superseded_at IS NOT NULL")
    op.create_unique_constraint(
        op.f("uq_recommendation_lists_handle_id_for_date_strategy_model_version"),
        "recommendation_lists",
        ["handle_id", "for_date", "strategy", "model_version"],
    )
    op.drop_constraint(
        op.f("ck_recommendation_lists_fallback_reason"), "recommendation_lists", type_="check"
    )
    op.drop_column("recommendation_lists", "fallback_reason")
    op.drop_column("recommendation_lists", "superseded_at")
    op.drop_column("skill_estimates", "delta_sigma")
