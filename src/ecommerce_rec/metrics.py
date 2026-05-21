from __future__ import annotations

from math import log2
from typing import Iterable, Mapping, Sequence


def _dedupe(seq: Sequence[int]) -> list[int]:
    seen: set[int] = set()
    out: list[int] = []
    for x in seq:
        if x not in seen:
            out.append(int(x))
            seen.add(int(x))
    return out


def precision_at_k(relevant: set[int], predicted: Sequence[int], k: int) -> float:
    if k <= 0:
        return 0.0
    pred = _dedupe(predicted)[:k]
    if not pred:
        return 0.0
    return sum(1 for item in pred if item in relevant) / k


def recall_at_k(relevant: set[int], predicted: Sequence[int], k: int) -> float:
    if not relevant or k <= 0:
        return 0.0
    pred = _dedupe(predicted)[:k]
    return sum(1 for item in pred if item in relevant) / len(relevant)


def hit_rate_at_k(relevant: set[int], predicted: Sequence[int], k: int) -> float:
    if not relevant or k <= 0:
        return 0.0
    pred = _dedupe(predicted)[:k]
    return float(any(item in relevant for item in pred))


def average_precision_at_k(relevant: set[int], predicted: Sequence[int], k: int) -> float:
    if not relevant or k <= 0:
        return 0.0
    pred = _dedupe(predicted)[:k]
    hits = 0
    score = 0.0
    for idx, item in enumerate(pred, start=1):
        if item in relevant:
            hits += 1
            score += hits / idx
    return score / min(len(relevant), k)


def ndcg_at_k(relevant: set[int], predicted: Sequence[int], k: int) -> float:
    if not relevant or k <= 0:
        return 0.0
    pred = _dedupe(predicted)[:k]
    dcg = 0.0
    for idx, item in enumerate(pred, start=1):
        if item in relevant:
            dcg += 1.0 / log2(idx + 1)
    ideal_len = min(len(relevant), k)
    idcg = sum(1.0 / log2(idx + 1) for idx in range(1, ideal_len + 1))
    return dcg / idcg if idcg else 0.0


def evaluate_ranking(
    truth: Mapping[int, set[int]],
    predictions: Mapping[int, Sequence[int]],
    k_values: Iterable[int] = (5, 10, 20),
    catalog_size: int | None = None,
) -> dict[str, float]:
    users = [user for user, items in truth.items() if items]
    if not users:
        return {f"recall@{k}": 0.0 for k in k_values}

    metrics: dict[str, float] = {}
    recommended_catalog: set[int] = set()
    for k in k_values:
        metrics[f"precision@{k}"] = sum(
            precision_at_k(truth[u], predictions.get(u, []), k) for u in users
        ) / len(users)
        metrics[f"recall@{k}"] = sum(
            recall_at_k(truth[u], predictions.get(u, []), k) for u in users
        ) / len(users)
        metrics[f"map@{k}"] = sum(
            average_precision_at_k(truth[u], predictions.get(u, []), k) for u in users
        ) / len(users)
        metrics[f"hit_rate@{k}"] = sum(
            hit_rate_at_k(truth[u], predictions.get(u, []), k) for u in users
        ) / len(users)
        metrics[f"ndcg@{k}"] = sum(
            ndcg_at_k(truth[u], predictions.get(u, []), k) for u in users
        ) / len(users)
        for pred in predictions.values():
            recommended_catalog.update(_dedupe(pred)[:k])
        if catalog_size:
            metrics[f"coverage@{k}"] = len(recommended_catalog) / catalog_size
    metrics["evaluated_users"] = float(len(users))
    return metrics
