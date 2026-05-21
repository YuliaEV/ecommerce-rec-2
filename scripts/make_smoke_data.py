#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make_smoke_data(out_dir: str | Path, n_users: int = 180, n_items: int = 80, random_state: int = 42) -> None:
    rng = np.random.default_rng(random_state)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_ts = pd.Timestamp("2024-01-01")
    events = []
    categories = rng.integers(1, 12, size=n_items)
    item_ids = np.arange(10_000, 10_000 + n_items)
    for user in range(1_000, 1_000 + n_users):
        preferred_categories = rng.choice(np.arange(1, 12), size=2, replace=False)
        candidate_items = item_ids[np.isin(categories, preferred_categories)]
        if len(candidate_items) < 5:
            candidate_items = item_ids
        n_events = int(rng.integers(8, 28))
        last_item = None
        for idx in range(n_events):
            item = int(rng.choice(candidate_items))
            event_type = rng.choice(["view", "addtocart", "transaction"], p=[0.74, 0.19, 0.07])
            if last_item is not None and rng.random() < 0.25:
                item = last_item
                event_type = rng.choice(["addtocart", "transaction"], p=[0.75, 0.25])
            ts = base_ts + pd.Timedelta(days=int(rng.integers(0, 60)), minutes=int(rng.integers(0, 1440)))
            transaction_id = int(rng.integers(1_000_000, 9_999_999)) if event_type == "transaction" else ""
            events.append({
                "timestamp": int(ts.timestamp() * 1000),
                "visitorid": user,
                "event": event_type,
                "itemid": item,
                "transactionid": transaction_id,
            })
            last_item = item
    events_df = pd.DataFrame(events).sort_values("timestamp")
    events_df.to_csv(out_dir / "events.csv", index=False)

    properties = []
    for item, cat in zip(item_ids, categories):
        properties.append({
            "timestamp": int(base_ts.timestamp() * 1000),
            "itemid": int(item),
            "property": "categoryid",
            "value": int(cat),
        })
        properties.append({
            "timestamp": int(base_ts.timestamp() * 1000),
            "itemid": int(item),
            "property": "available",
            "value": 1,
        })
    pd.DataFrame(properties).to_csv(out_dir / "item_properties.csv", index=False)
    category_tree = pd.DataFrame({
        "categoryid": list(range(1, 12)),
        "parentid": [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5],
    })
    category_tree.to_csv(out_dir / "category_tree.csv", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate deterministic smoke dataset")
    parser.add_argument("--out", default="data/raw")
    parser.add_argument("--n-users", type=int, default=180)
    parser.add_argument("--n-items", type=int, default=80)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    make_smoke_data(args.out, args.n_users, args.n_items, args.random_state)
    print(f"Smoke data written to {args.out}")


if __name__ == "__main__":
    main()
