from __future__ import annotations

import logging
import math
import pickle
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

from .config import EVENT_WEIGHTS, RANDOM_STATE
from .features import build_category_top_items, latest_item_categories

logger = logging.getLogger(__name__)


@dataclass
class Recommendation:
    item_id: int
    score: float
    reason: str = "hybrid"


@dataclass
class HybridItemRecommender:
    """Hybrid recommender for event logs.

    The model combines:
    1. time-decayed weighted popularity;
    2. item-item co-occurrence from user histories;
    3. category popularity fallback if item categories are available.

    It is deliberately implemented without heavy external recommender libraries so the
    project is reproducible in a small Python environment and easy to review.
    """

    alpha: float = 0.75
    popularity_weight: float = 0.15
    category_weight: float = 0.10
    k_similar: int = 50
    max_history_per_user: int = 30
    max_users_in_model: int = 200_000
    max_cooccurrence_users: int = 300_000
    top_items_for_cooccurrence: int = 20_000
    half_life_days: float = 30.0
    min_item_interactions: int = 2
    random_state: int = RANDOM_STATE
    event_weights: dict[str, float] = field(default_factory=lambda: EVENT_WEIGHTS.copy())
    model_version: str = "smoke"

    global_items: list[int] = field(default_factory=list)
    global_scores: dict[int, float] = field(default_factory=dict)
    similar_items: dict[int, list[tuple[int, float]]] = field(default_factory=dict)
    user_histories: dict[int, list[int]] = field(default_factory=dict)
    purchased_by_user: dict[int, set[int]] = field(default_factory=dict)
    item_categories: dict[int, int] = field(default_factory=dict)
    category_top_items: dict[int, list[int]] = field(default_factory=dict)
    metadata: dict[str, object] = field(default_factory=dict)

    def fit(self, events: pd.DataFrame, item_properties: pd.DataFrame | None = None) -> "HybridItemRecommender":
        if events.empty:
            raise ValueError("Cannot fit recommender on an empty events dataframe")
        df = events.copy().sort_values("event_time")
        df["weight"] = df["event"].map(self.event_weights).fillna(0.5).astype(float)
        max_time = df["event_time"].max()
        age_days = (max_time - df["event_time"]).dt.total_seconds().div(86400).clip(lower=0)
        decay = 0.5 ** (age_days / self.half_life_days)
        df["weighted_score"] = df["weight"] * decay

        item_scores = df.groupby("itemid")["weighted_score"].sum().sort_values(ascending=False)
        item_counts = df.groupby("itemid").size()
        item_scores = item_scores[item_counts[item_scores.index] >= self.min_item_interactions]
        if item_scores.empty:
            item_scores = df.groupby("itemid")["weighted_score"].sum().sort_values(ascending=False)
        self.global_scores = {int(item): float(score) for item, score in item_scores.items()}
        self.global_items = [int(item) for item in item_scores.index.tolist()]

        self.user_histories = self._build_user_histories(df)
        self.purchased_by_user = self._build_purchased_items(df)
        self.similar_items = self._build_cooccurrence(df) if self.k_similar > 0 and self.alpha > 0 else {}
        self.item_categories = latest_item_categories(item_properties)
        self.category_top_items = build_category_top_items(self.global_scores, self.item_categories, top_n=100)
        self.metadata = {
            "n_events": int(len(df)),
            "n_users": int(df["visitorid"].nunique()),
            "n_items": int(df["itemid"].nunique()),
            "n_global_items": int(len(self.global_items)),
            "n_item_categories": int(len(self.item_categories)),
            "model_type": "hybrid_item_cooccurrence",
        }
        return self

    def _build_user_histories(self, df: pd.DataFrame) -> dict[int, list[int]]:
        histories: dict[int, list[int]] = {}
        recent_users = (
            df.groupby("visitorid")["event_time"].max().sort_values(ascending=False).head(self.max_users_in_model).index
        )
        filtered = df[df["visitorid"].isin(recent_users)]
        for user_id, group in filtered.groupby("visitorid", sort=False):
            histories[int(user_id)] = self._recent_unique_items(group)
        return histories

    def _build_purchased_items(self, df: pd.DataFrame) -> dict[int, set[int]]:
        purchased = df[df["event"] == "transaction"]
        out: dict[int, set[int]] = {}
        for user_id, group in purchased.groupby("visitorid", sort=False):
            out[int(user_id)] = set(map(int, group["itemid"].tolist()))
        return out

    def _recent_unique_items(self, group: pd.DataFrame) -> list[int]:
        items: list[int] = []
        seen: set[int] = set()
        for item in group.sort_values("event_time", ascending=False)["itemid"].tolist():
            item = int(item)
            if item not in seen:
                items.append(item)
                seen.add(item)
            if len(items) >= self.max_history_per_user:
                break
        return items

    def _build_cooccurrence(self, df: pd.DataFrame) -> dict[int, list[tuple[int, float]]]:
        top_items = set(self.global_items[: self.top_items_for_cooccurrence])
        filtered = df[df["itemid"].isin(top_items)].copy()
        recent_users = (
            filtered.groupby("visitorid")["event_time"].max()
            .sort_values(ascending=False)
            .head(self.max_cooccurrence_users)
            .index
        )
        filtered = filtered[filtered["visitorid"].isin(recent_users)]
        pair_scores: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
        item_norm = {item: math.sqrt(max(score, 1e-9)) for item, score in self.global_scores.items()}

        for _, group in filtered.groupby("visitorid", sort=False):
            group = group.sort_values("event_time", ascending=False)
            item_weights = group.groupby("itemid")["weight"].max().sort_values(ascending=False)
            items = [int(item) for item in item_weights.index[: self.max_history_per_user]]
            if len(items) < 2:
                continue
            weights = {int(item): float(item_weights.loc[item]) for item in items}
            for i, item_i in enumerate(items):
                for item_j in items[i + 1 :]:
                    if item_i == item_j:
                        continue
                    score = math.sqrt(weights[item_i] * weights[item_j])
                    pair_scores[item_i][item_j] += score
                    pair_scores[item_j][item_i] += score

        similar: dict[int, list[tuple[int, float]]] = {}
        for item_i, neighbors in pair_scores.items():
            normalized = []
            norm_i = item_norm.get(item_i, 1.0)
            for item_j, score in neighbors.items():
                norm_j = item_norm.get(item_j, 1.0)
                normalized.append((item_j, score / (norm_i * norm_j)))
            similar[item_i] = sorted(normalized, key=lambda x: x[1], reverse=True)[: self.k_similar]
        return similar

    def recommend(
        self,
        visitorid: int | None = None,
        history_item_ids: Sequence[int] | None = None,
        exclude_item_ids: Iterable[int] | None = None,
        k: int = 10,
    ) -> list[Recommendation]:
        if k <= 0:
            return []
        history: list[int] = []
        if history_item_ids:
            history.extend(int(x) for x in history_item_ids)
        if visitorid is not None and int(visitorid) in self.user_histories:
            history.extend(self.user_histories[int(visitorid)])

        # Deduplicate while preserving recency order.
        seen: set[int] = set()
        history = [x for x in history if not (x in seen or seen.add(x))]

        exclude = set(int(x) for x in (exclude_item_ids or []))
        if visitorid is not None:
            exclude.update(self.purchased_by_user.get(int(visitorid), set()))
        exclude.update(history[:1])  # do not immediately recommend the same last item

        scores: dict[int, float] = defaultdict(float)
        reasons: dict[int, str] = {}

        for rank, item_id in enumerate(history[: self.max_history_per_user]):
            recency_multiplier = 1.0 / (rank + 1)
            for neighbor_id, sim_score in self.similar_items.get(int(item_id), []):
                if neighbor_id not in exclude:
                    scores[neighbor_id] += self.alpha * recency_multiplier * sim_score
                    reasons.setdefault(neighbor_id, "cooccurrence")
            category_id = self.item_categories.get(int(item_id))
            if category_id is not None:
                for pos, candidate in enumerate(self.category_top_items.get(category_id, [])[: max(k * 3, 20)]):
                    if candidate not in exclude:
                        scores[candidate] += self.category_weight * recency_multiplier / (pos + 1)
                        reasons.setdefault(candidate, "category")

        # Popularity fallback fills the list and handles cold-start users.
        for pos, item_id in enumerate(self.global_items[: max(k * 10, 200)]):
            if item_id not in exclude:
                scores[item_id] += self.popularity_weight / (pos + 1)
                reasons.setdefault(item_id, "popularity")

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
        return [Recommendation(item_id=int(item), score=float(score), reason=reasons.get(item, "hybrid")) for item, score in ranked]

    def recommend_items(
        self,
        visitorid: int | None = None,
        history_item_ids: Sequence[int] | None = None,
        exclude_item_ids: Iterable[int] | None = None,
        k: int = 10,
    ) -> list[int]:
        return [rec.item_id for rec in self.recommend(visitorid, history_item_ids, exclude_item_ids, k)]


def save_model(model: HybridItemRecommender, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(model, f)


def load_model(path: str | Path) -> HybridItemRecommender:
    with Path(path).open("rb") as f:
        model = pickle.load(f)
    if not isinstance(model, HybridItemRecommender):
        raise TypeError(f"Expected HybridItemRecommender, got {type(model)!r}")
    return model
