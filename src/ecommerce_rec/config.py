from __future__ import annotations

from dataclasses import dataclass, field

RANDOM_STATE = 42
TARGET_EVENTS = {"addtocart", "transaction"}
EVENT_WEIGHTS = {
    "view": 1.0,
    "addtocart": 5.0,
    "transaction": 8.0,
}


@dataclass(frozen=True)
class TrainingConfig:
    """Default training configuration used by notebooks, CLI and Airflow."""

    random_state: int = RANDOM_STATE
    validation_days: int = 14
    max_eval_users: int = 5000
    k_values: tuple[int, ...] = (5, 10, 20)
    event_weights: dict[str, float] = field(default_factory=lambda: EVENT_WEIGHTS.copy())
    target_events: set[str] = field(default_factory=lambda: TARGET_EVENTS.copy())
