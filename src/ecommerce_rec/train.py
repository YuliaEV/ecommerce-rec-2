from __future__ import annotations

import argparse
import json
import logging
import tempfile
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import RANDOM_STATE, TARGET_EVENTS, TrainingConfig
from .io import load_events, load_item_properties
from .metrics import evaluate_ranking
from .recommenders import HybridItemRecommender, save_model

logger = logging.getLogger(__name__)


def temporal_split(events: pd.DataFrame, validation_days: int = 14) -> tuple[pd.DataFrame, pd.DataFrame]:
    if "event_time" not in events.columns:
        raise ValueError("events dataframe must contain event_time column")
    max_time = events["event_time"].max()
    cutoff = max_time - pd.Timedelta(days=validation_days)
    train = events[events["event_time"] < cutoff].copy()
    valid = events[events["event_time"] >= cutoff].copy()
    if train.empty or valid.empty:
        cutoff = events["event_time"].quantile(0.8)
        train = events[events["event_time"] < cutoff].copy()
        valid = events[events["event_time"] >= cutoff].copy()
    return train, valid


def build_ground_truth(validation_events: pd.DataFrame, target_events: Iterable[str] = TARGET_EVENTS) -> dict[int, set[int]]:
    target_set = set(target_events)
    target = validation_events[validation_events["event"].isin(target_set)]
    truth: dict[int, set[int]] = {}
    for visitorid, group in target.groupby("visitorid"):
        truth[int(visitorid)] = set(map(int, group["itemid"].tolist()))
    return truth


def evaluate_model(
    model: HybridItemRecommender,
    validation_events: pd.DataFrame,
    k_values: Iterable[int] = (5, 10, 20),
    max_eval_users: int = 5000,
    random_state: int = RANDOM_STATE,
) -> dict[str, float]:
    truth = build_ground_truth(validation_events)
    users = sorted(truth)
    if max_eval_users and len(users) > max_eval_users:
        rng = np.random.default_rng(random_state)
        users = sorted(rng.choice(users, size=max_eval_users, replace=False).tolist())
        truth = {user: truth[user] for user in users}
    max_k = max(k_values)
    predictions = {user: model.recommend_items(visitorid=user, k=max_k) for user in users}
    return evaluate_ranking(truth, predictions, k_values=k_values, catalog_size=len(model.global_items))


def _try_start_mlflow(mlflow_tracking_uri: str | None, experiment_name: str):
    if not mlflow_tracking_uri:
        return None
    try:
        import mlflow

        mlflow.set_tracking_uri(mlflow_tracking_uri)
        mlflow.set_experiment(experiment_name)
        return mlflow
    except Exception as exc:  # pragma: no cover - defensive fallback
        logger.warning("MLflow logging disabled: %s", exc)
        return None


def run_training(
    events_path: str | Path,
    model_out: str | Path = "models/model.bin",
    item_properties_path: str | Path | None = None,
    validation_days: int = 14,
    max_rows: int | None = None,
    max_eval_users: int = 5000,
    mlflow_tracking_uri: str | None = None,
    experiment_name: str = "ecommerce-recommendations",
    random_state: int = RANDOM_STATE,
) -> dict[str, float]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    events = load_events(events_path, max_rows=max_rows)
    item_properties = load_item_properties(item_properties_path) if item_properties_path else None
    train_events, valid_events = temporal_split(events, validation_days=validation_days)
    logger.info("Train events: %d, validation events: %d", len(train_events), len(valid_events))

    mlflow = _try_start_mlflow(mlflow_tracking_uri, experiment_name)
    model_specs = [
        ("popularity", {"alpha": 0.0, "category_weight": 0.0, "k_similar": 0, "popularity_weight": 1.0}),
        ("cooccurrence", {"alpha": 1.0, "category_weight": 0.0, "popularity_weight": 0.05}),
        ("hybrid", {"alpha": 0.75, "category_weight": 0.10, "popularity_weight": 0.15}),
    ]

    best_name = ""
    best_metric = -1.0
    best_model: HybridItemRecommender | None = None
    best_metrics: dict[str, float] = {}

    for name, params in model_specs:
        model = HybridItemRecommender(random_state=random_state, model_version=name, **params)
        if mlflow:
            run_ctx = mlflow.start_run(run_name=name)
        else:
            run_ctx = None
        try:
            if run_ctx:
                run_ctx.__enter__()
                mlflow.log_params(params)
                mlflow.log_param("validation_days", validation_days)
                mlflow.log_param("random_state", random_state)
                mlflow.log_param("train_events", len(train_events))
            model.fit(train_events, item_properties=item_properties)
            metrics = evaluate_model(model, valid_events, max_eval_users=max_eval_users, random_state=random_state)
            metrics = {k: float(v) for k, v in metrics.items()}
            logger.info("%s metrics: %s", name, metrics)
            if mlflow:
                mlflow.log_metrics(metrics)
                mlflow.log_dict(model.metadata, "model_metadata.json")
                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp_model = Path(tmpdir) / f"{name}_model.bin"
                    save_model(model, tmp_model)
                    mlflow.log_artifact(str(tmp_model), artifact_path="model")
            target_metric = metrics.get("map@10", metrics.get("recall@10", 0.0))
            if target_metric > best_metric:
                best_metric = target_metric
                best_name = name
                best_model = model
                best_metrics = metrics
        finally:
            if run_ctx:
                run_ctx.__exit__(None, None, None)

    if best_model is None:
        raise RuntimeError("No model was trained")
    best_model.model_version = best_name
    save_model(best_model, model_out)
    metrics_out = Path(model_out).with_suffix(".metrics.json")
    metrics_out.write_text(json.dumps({"best_model": best_name, **best_metrics}, indent=2), encoding="utf-8")
    logger.info("Saved best model '%s' to %s", best_name, model_out)
    return {"best_model": best_name, **best_metrics}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train e-commerce recommender")
    parser.add_argument("--events", default="data/raw/events.csv", help="Path to events.csv")
    parser.add_argument("--item-properties", default="data/raw/item_properties.csv", help="Path to item_properties.csv")
    parser.add_argument("--model-out", default="models/model.bin", help="Output pickle path")
    parser.add_argument("--validation-days", type=int, default=14)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--max-eval-users", type=int, default=5000)
    parser.add_argument("--mlflow-uri", default=None, help="MLflow tracking URI, e.g. http://127.0.0.1:5000")
    parser.add_argument("--experiment-name", default="ecommerce-recommendations")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = run_training(
        events_path=args.events,
        item_properties_path=args.item_properties if Path(args.item_properties).exists() else None,
        model_out=args.model_out,
        validation_days=args.validation_days,
        max_rows=args.max_rows,
        max_eval_users=args.max_eval_users,
        mlflow_tracking_uri=args.mlflow_uri,
        experiment_name=args.experiment_name,
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
