from __future__ import annotations

import re
from typing import Any

import pandas as pd


def extract_numeric_category(value: Any) -> int | None:
    """Extract integer category id from RetailRocket property values."""
    if pd.isna(value):
        return None
    text = str(value)
    match = re.search(r"-?\d+", text)
    if not match:
        return None
    try:
        return int(match.group(0))
    except ValueError:
        return None


def latest_item_categories(item_properties: pd.DataFrame | None) -> dict[int, int]:
    """Return latest known category for each item from item_properties."""
    if item_properties is None or item_properties.empty:
        return {}
    required = {"itemid", "property", "value"}
    if not required.issubset(item_properties.columns):
        return {}

    df = item_properties[item_properties["property"].astype(str).str.lower() == "categoryid"].copy()
    if df.empty:
        return {}
    df["categoryid"] = df["value"].map(extract_numeric_category)
    df = df.dropna(subset=["itemid", "categoryid"])
    if "event_time" in df.columns:
        df = df.sort_values("event_time")
    latest = df.groupby("itemid", as_index=False).tail(1)
    return dict(zip(latest["itemid"].astype(int), latest["categoryid"].astype(int)))


def build_category_top_items(
    item_scores: dict[int, float],
    item_categories: dict[int, int],
    top_n: int = 100,
) -> dict[int, list[int]]:
    """Build per-category popularity fallbacks."""
    by_category: dict[int, list[tuple[int, float]]] = {}
    for item_id, category_id in item_categories.items():
        if item_id in item_scores:
            by_category.setdefault(category_id, []).append((item_id, item_scores[item_id]))
    return {
        category: [item for item, _ in sorted(items, key=lambda x: x[1], reverse=True)[:top_n]]
        for category, items in by_category.items()
    }


def add_session_ids(events: pd.DataFrame, session_gap_minutes: int = 30) -> pd.DataFrame:
    """Approximate sessions by visitor and inactivity gap."""
    df = events.sort_values(["visitorid", "event_time"]).copy()
    gap = df.groupby("visitorid")["event_time"].diff().dt.total_seconds().div(60)
    new_session = gap.isna() | (gap > session_gap_minutes)
    df["session_index"] = new_session.groupby(df["visitorid"]).cumsum().astype(int)
    df["session_id"] = df["visitorid"].astype(str) + "_" + df["session_index"].astype(str)
    return df
