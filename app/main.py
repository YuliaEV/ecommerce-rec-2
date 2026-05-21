from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from ecommerce_rec.monitoring import (
    COLD_START_REQUESTS,
    MODEL_INFO,
    RECOMMENDATIONS_RETURNED,
    observe_request,
)
from ecommerce_rec.recommenders import HybridItemRecommender, load_model

logger = logging.getLogger(__name__)
MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.bin"))

app = FastAPI(
    title="E-commerce Recommendation API",
    description="Hybrid item recommendation service optimized for add-to-cart events.",
    version="0.1.0",
)
model: HybridItemRecommender | None = None


class RecommendRequest(BaseModel):
    visitorid: int | None = Field(default=None, description="Known visitor id from events.csv")
    history_item_ids: list[int] = Field(default_factory=list, description="Recent item ids viewed or added by the visitor")
    exclude_item_ids: list[int] = Field(default_factory=list, description="Items to exclude from recommendations")
    k: Annotated[int, Field(ge=1, le=100)] = 10


class RecommendationItem(BaseModel):
    item_id: int
    score: float
    reason: str


class RecommendResponse(BaseModel):
    visitorid: int | None
    recommendations: list[RecommendationItem]
    model_version: str
    fallback_used: bool


@app.on_event("startup")
def load_recommender() -> None:
    global model
    if not MODEL_PATH.exists():
        logger.warning("Model file does not exist: %s", MODEL_PATH)
        model = None
        return
    model = load_model(MODEL_PATH)
    MODEL_INFO.labels(
        model_version=model.model_version,
        model_type=str(model.metadata.get("model_type", "hybrid_item_cooccurrence")),
    ).set(1)
    logger.info("Loaded model from %s", MODEL_PATH)


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok" if model is not None else "model_not_loaded",
        "model_path": str(MODEL_PATH),
        "model_version": getattr(model, "model_version", None),
    }


@app.post("/recommend", response_model=RecommendResponse)
def recommend(payload: RecommendRequest) -> RecommendResponse:
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    with observe_request("recommend"):
        known_user = payload.visitorid is not None and payload.visitorid in model.user_histories
        fallback_used = not known_user and not payload.history_item_ids
        if fallback_used:
            COLD_START_REQUESTS.inc()
        recs = model.recommend(
            visitorid=payload.visitorid,
            history_item_ids=payload.history_item_ids,
            exclude_item_ids=payload.exclude_item_ids,
            k=payload.k,
        )
        RECOMMENDATIONS_RETURNED.inc(len(recs))
        return RecommendResponse(
            visitorid=payload.visitorid,
            recommendations=[RecommendationItem(item_id=r.item_id, score=r.score, reason=r.reason) for r in recs],
            model_version=model.model_version,
            fallback_used=fallback_used,
        )


@app.post("/feedback")
def feedback(event: dict[str, object]) -> dict[str, object]:
    # In production this endpoint would write events to Kafka/Postgres/S3.
    # For the project we expose the endpoint to show how online labels can be collected.
    with observe_request("feedback"):
        return {"status": "accepted", "received_fields": sorted(event.keys())}


@app.get("/metrics")
def metrics() -> PlainTextResponse:
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)
