"""``GET /model``: model card data (PLAN.md §6). Thin: the logic is in services/recommender.py."""

from __future__ import annotations

from fastapi import APIRouter

from ..schemas.recommendations import ModelCard
from .recommendations import RecommenderDep

router = APIRouter(tags=["model"])


@router.get("/model", response_model=ModelCard)
async def model_card(service: RecommenderDep) -> ModelCard:
    """Bundle metadata (data, split dates, offline test metrics with CIs, gate) and the online
    hit rate of served lists."""
    return await service.model_card()
