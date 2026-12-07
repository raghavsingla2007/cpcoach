"""Load a handle's history and the problem catalog from Postgres as ``cpcoach_core`` records.

This is the **online** input of the point-in-time code (user state, candidates, features):
the ML pipeline builds the very same records from the snapshot
(``cpcoach_ml.dataset.load``), and the train/serve parity test checks that both give identical
candidates and features. Times are converted to Unix seconds; problem keys are
``problems.id``.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from cpcoach_core.attempts import SubmissionRecord
from cpcoach_core.problems import ProblemRecord
from cpcoach_core.rating_history import RatingChangeRecord

from ..db.models import Contest, Problem, ProblemTag, RatingChange, Submission


@dataclass(frozen=True)
class UserHistory:
    submissions: list[SubmissionRecord[int]]
    rating_changes: list[RatingChangeRecord]


async def load_submission_records(
    session: AsyncSession, handle_id: int
) -> list[SubmissionRecord[int]]:
    result = await session.execute(
        select(
            Submission.id,
            Submission.problem_id,
            Submission.contest_id,
            Submission.created_at,
            Submission.participant_type,
            Submission.verdict,
        )
        .where(Submission.handle_id == handle_id)
        .order_by(Submission.id)
    )
    return [
        SubmissionRecord(
            id=sid,
            problem=problem_id,
            contest_id=contest_id,
            created_at=int(created_at.timestamp()),
            participant_type=ptype,
            verdict=verdict,
        )
        for sid, problem_id, contest_id, created_at, ptype, verdict in result
    ]


async def load_rating_change_records(
    session: AsyncSession, handle_id: int
) -> list[RatingChangeRecord]:
    result = await session.execute(
        select(
            RatingChange.contest_id,
            RatingChange.rated_at,
            RatingChange.old_rating,
            RatingChange.new_rating,
        )
        .where(RatingChange.handle_id == handle_id)
        .order_by(RatingChange.rated_at, RatingChange.contest_id)
    )
    return [
        RatingChangeRecord(
            contest_id=cid, rated_at=int(rated_at.timestamp()), old_rating=old, new_rating=new
        )
        for cid, rated_at, old, new in result
    ]


async def load_user_history(session: AsyncSession, handle_id: int) -> UserHistory:
    return UserHistory(
        submissions=await load_submission_records(session, handle_id),
        rating_changes=await load_rating_change_records(session, handle_id),
    )


async def load_problem_records(session: AsyncSession) -> list[ProblemRecord[int]]:
    """Every stored problem with its tags and its contest's name and start time."""
    tags = (
        select(ProblemTag.problem_id, func.array_agg(ProblemTag.tag).label("tags"))
        .group_by(ProblemTag.problem_id)
        .subquery()
    )
    result = await session.execute(
        select(
            Problem.id,
            Problem.contest_id,
            Problem.index,
            Problem.rating,
            tags.c.tags,
            Contest.name,
            Contest.start_time,
        )
        .outerjoin(tags, tags.c.problem_id == Problem.id)
        .outerjoin(Contest, Contest.id == Problem.contest_id)
        .order_by(Problem.id)
    )
    return [
        ProblemRecord(
            key=pid,
            contest_id=contest_id,
            index=index,
            rating=rating,
            tags=sorted(tag_list or []),
            contest_name=name,
            contest_start=None if start is None else int(start.timestamp()),
        )
        for pid, contest_id, index, rating, tag_list, name, start in result
    ]
