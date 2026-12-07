"""Initial schema: the trimmed data model of PLAN.md §3 (see cpcoach_api.db.models).

Revision ID: 0001
Revises:
Create Date: 2026-12-07 06:34:52.622402+00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # cf_handles.handle is citext (case-insensitive unique handles). Available on Neon and in
    # the postgres:16 image; IF NOT EXISTS keeps reruns and pre-provisioned databases happy.
    op.execute("CREATE EXTENSION IF NOT EXISTS citext")
    op.create_table(
        "cf_handles",
        sa.Column("id", sa.Integer(), sa.Identity(always=False), nullable=False),
        sa.Column("handle", postgresql.CITEXT(), nullable=False),
        sa.Column("rating", sa.Integer(), nullable=True),
        sa.Column("max_rating", sa.Integer(), nullable=True),
        sa.Column("rank", sa.Text(), nullable=True),
        sa.Column("contest_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("last_submission_id", sa.BigInteger(), nullable=True),
        sa.Column("last_synced_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_viewed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_cf_handles")),
        sa.UniqueConstraint("handle", name=op.f("uq_cf_handles_handle")),
    )
    op.create_index("ix_cf_handles_last_viewed_at", "cf_handles", ["last_viewed_at"], unique=False)
    op.create_table(
        "contest_pools",
        sa.Column("contest_id", sa.Integer(), autoincrement=False, nullable=False),
        sa.Column("division", sa.Text(), nullable=True),
        sa.Column("old_ratings", postgresql.ARRAY(sa.Integer()), nullable=False),
        sa.Column(
            "fetched_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("contest_id", name=op.f("pk_contest_pools")),
    )
    op.create_table(
        "contests",
        sa.Column("id", sa.Integer(), autoincrement=False, nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("division", sa.Text(), nullable=True),
        sa.Column("phase", sa.Text(), nullable=False),
        sa.Column("start_time", sa.DateTime(timezone=True), nullable=True),
        sa.Column("duration_s", sa.Integer(), nullable=False),
        sa.Column("is_rated", sa.Boolean(), nullable=True),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_contests")),
    )
    op.create_index(
        "ix_contests_phase_start_time", "contests", ["phase", "start_time"], unique=False
    )
    op.create_table(
        "problems",
        sa.Column("id", sa.Integer(), sa.Identity(always=False), nullable=False),
        sa.Column("contest_id", sa.Integer(), nullable=False),
        sa.Column("index", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("rating", sa.Integer(), nullable=True),
        sa.Column("solved_count", sa.Integer(), nullable=True),
        sa.Column("in_problemset", sa.Boolean(), server_default="false", nullable=False),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_problems")),
        sa.UniqueConstraint("contest_id", "index", name=op.f("uq_problems_contest_id_index")),
    )
    op.create_index("ix_problems_rating", "problems", ["rating"], unique=False)
    op.create_table(
        "attempts",
        sa.Column("handle_id", sa.Integer(), nullable=False),
        sa.Column("problem_id", sa.Integer(), nullable=False),
        sa.Column("context", sa.Text(), nullable=False),
        sa.Column("first_submit_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("solved_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("n_wrong_before_ac", sa.Integer(), server_default="0", nullable=False),
        sa.CheckConstraint(
            "context IN ('contest', 'practice', 'virtual', 'upsolve')",
            name=op.f("ck_attempts_context"),
        ),
        sa.ForeignKeyConstraint(
            ["handle_id"],
            ["cf_handles.id"],
            name=op.f("fk_attempts_handle_id_cf_handles"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["problem_id"], ["problems.id"], name=op.f("fk_attempts_problem_id_problems")
        ),
        sa.PrimaryKeyConstraint("handle_id", "problem_id", "context", name=op.f("pk_attempts")),
    )
    op.create_table(
        "problem_tags",
        sa.Column("problem_id", sa.Integer(), nullable=False),
        sa.Column("tag", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(
            ["problem_id"],
            ["problems.id"],
            name=op.f("fk_problem_tags_problem_id_problems"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("problem_id", "tag", name=op.f("pk_problem_tags")),
    )
    op.create_index("ix_problem_tags_tag", "problem_tags", ["tag"], unique=False)
    op.create_table(
        "rating_changes",
        sa.Column("handle_id", sa.Integer(), nullable=False),
        sa.Column("contest_id", sa.Integer(), autoincrement=False, nullable=False),
        sa.Column("rank", sa.Integer(), nullable=False),
        sa.Column("old_rating", sa.Integer(), nullable=False),
        sa.Column("new_rating", sa.Integer(), nullable=False),
        sa.Column("rated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["handle_id"],
            ["cf_handles.id"],
            name=op.f("fk_rating_changes_handle_id_cf_handles"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("handle_id", "contest_id", name=op.f("pk_rating_changes")),
    )
    op.create_table(
        "recommendation_lists",
        sa.Column("id", sa.Integer(), sa.Identity(always=False), nullable=False),
        sa.Column("handle_id", sa.Integer(), nullable=False),
        sa.Column("for_date", sa.Date(), nullable=False),
        sa.Column("strategy", sa.Text(), nullable=False),
        sa.Column("model_version", sa.Text(), nullable=False),
        sa.Column(
            "generated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "strategy IN ('ltr', 'baseline')", name=op.f("ck_recommendation_lists_strategy")
        ),
        sa.ForeignKeyConstraint(
            ["handle_id"],
            ["cf_handles.id"],
            name=op.f("fk_recommendation_lists_handle_id_cf_handles"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_recommendation_lists")),
        sa.UniqueConstraint(
            "handle_id",
            "for_date",
            "strategy",
            "model_version",
            name=op.f("uq_recommendation_lists_handle_id_for_date_strategy_model_version"),
        ),
    )
    op.create_table(
        "skill_estimates",
        sa.Column("handle_id", sa.Integer(), nullable=False),
        sa.Column("tag", sa.Text(), nullable=False),
        sa.Column("theta", sa.Double(), nullable=False),
        sa.Column("sigma", sa.Double(), nullable=False),
        sa.Column("n_obs", sa.Integer(), nullable=False),
        sa.Column("model_version", sa.Text(), nullable=False),
        sa.Column(
            "computed_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["handle_id"],
            ["cf_handles.id"],
            name=op.f("fk_skill_estimates_handle_id_cf_handles"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("handle_id", "tag", name=op.f("pk_skill_estimates")),
    )
    op.create_table(
        "submissions",
        sa.Column("handle_id", sa.Integer(), nullable=False),
        sa.Column("id", sa.BigInteger(), autoincrement=False, nullable=False),
        sa.Column("problem_id", sa.Integer(), nullable=False),
        sa.Column("contest_id", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("relative_time_s", sa.BigInteger(), nullable=False),
        sa.Column("participant_type", sa.Text(), nullable=False),
        sa.Column("verdict", sa.Text(), nullable=True),
        sa.Column("language", sa.Text(), nullable=False),
        sa.Column("passed_tests", sa.Integer(), server_default="0", nullable=False),
        sa.ForeignKeyConstraint(
            ["handle_id"],
            ["cf_handles.id"],
            name=op.f("fk_submissions_handle_id_cf_handles"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["problem_id"], ["problems.id"], name=op.f("fk_submissions_problem_id_problems")
        ),
        sa.PrimaryKeyConstraint("handle_id", "id", name=op.f("pk_submissions")),
    )
    op.create_index(
        "ix_submissions_handle_id_created_at",
        "submissions",
        ["handle_id", "created_at"],
        unique=False,
    )
    op.create_index(
        "ix_submissions_handle_id_problem_id",
        "submissions",
        ["handle_id", "problem_id"],
        unique=False,
    )
    op.create_table(
        "recommendation_items",
        sa.Column("list_id", sa.Integer(), nullable=False),
        sa.Column("rank", sa.SmallInteger(), autoincrement=False, nullable=False),
        sa.Column("problem_id", sa.Integer(), nullable=False),
        sa.Column("score", sa.Double(), nullable=False),
        sa.Column(
            "reasons", postgresql.JSONB(astext_type=sa.Text()), server_default="[]", nullable=False
        ),
        sa.Column("solved_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["list_id"],
            ["recommendation_lists.id"],
            name=op.f("fk_recommendation_items_list_id_recommendation_lists"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["problem_id"],
            ["problems.id"],
            name=op.f("fk_recommendation_items_problem_id_problems"),
        ),
        sa.PrimaryKeyConstraint("list_id", "rank", name=op.f("pk_recommendation_items")),
    )


def downgrade() -> None:
    # The citext extension is left installed: it is database-wide and harmless.
    op.drop_table("recommendation_items")
    op.drop_index("ix_submissions_handle_id_problem_id", table_name="submissions")
    op.drop_index("ix_submissions_handle_id_created_at", table_name="submissions")
    op.drop_table("submissions")
    op.drop_table("skill_estimates")
    op.drop_table("recommendation_lists")
    op.drop_table("rating_changes")
    op.drop_index("ix_problem_tags_tag", table_name="problem_tags")
    op.drop_table("problem_tags")
    op.drop_table("attempts")
    op.drop_index("ix_problems_rating", table_name="problems")
    op.drop_table("problems")
    op.drop_index("ix_contests_phase_start_time", table_name="contests")
    op.drop_table("contests")
    op.drop_table("contest_pools")
    op.drop_index("ix_cf_handles_last_viewed_at", table_name="cf_handles")
    op.drop_table("cf_handles")
