from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import pandas as pd

logger = logging.getLogger(__name__)


def _read_csv(path: Path, max_rows: int | None = None) -> pd.DataFrame:
    logger.info("Reading %s", path)
    return pd.read_csv(path, nrows=max_rows)


def normalize_event_frame(events: pd.DataFrame) -> pd.DataFrame:
    """Normalize event log columns and parse millisecond timestamps."""
    required = {"timestamp", "visitorid", "event", "itemid"}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"events.csv is missing required columns: {sorted(missing)}")

    df = events.copy()
    df["event"] = df["event"].astype(str).str.lower().str.strip()
    df["visitorid"] = pd.to_numeric(df["visitorid"], errors="coerce").astype("Int64")
    df["itemid"] = pd.to_numeric(df["itemid"], errors="coerce").astype("Int64")
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df["event_time"] = pd.to_datetime(df["timestamp"], unit="ms", errors="coerce")
    df = df.dropna(subset=["visitorid", "itemid", "timestamp", "event_time"])
    df["visitorid"] = df["visitorid"].astype(int)
    df["itemid"] = df["itemid"].astype(int)
    return df.sort_values("event_time").reset_index(drop=True)


def load_events(path: str | Path, max_rows: int | None = None) -> pd.DataFrame:
    return normalize_event_frame(_read_csv(Path(path), max_rows=max_rows))


def load_category_tree(path: str | Path | None) -> pd.DataFrame | None:
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        return None
    df = _read_csv(p)
    # RetailRocket uses categoryid,parentid; assignment wording may use parentid,childid.
    lower_map = {c: c.lower().strip() for c in df.columns}
    df = df.rename(columns=lower_map)
    return df


def _find_item_property_files(path_or_dir: Path) -> list[Path]:
    if path_or_dir.is_file():
        return [path_or_dir]
    candidates = sorted(path_or_dir.glob("item_properties*.csv"))
    if not candidates:
        candidates = sorted(path_or_dir.glob("*properties*.csv"))
    return candidates


def load_item_properties(path_or_dir: str | Path | None, max_rows: int | None = None) -> pd.DataFrame | None:
    if path_or_dir is None:
        return None
    path = Path(path_or_dir)
    if not path.exists():
        return None
    files = _find_item_property_files(path)
    if not files:
        return None

    frames: list[pd.DataFrame] = []
    remaining = max_rows
    for file in files:
        nrows = remaining if remaining is not None else None
        frame = _read_csv(file, max_rows=nrows)
        frames.append(frame)
        if remaining is not None:
            remaining -= len(frame)
            if remaining <= 0:
                break
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    df.columns = [c.lower().strip() for c in df.columns]
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
        df["event_time"] = pd.to_datetime(df["timestamp"], unit="ms", errors="coerce")
    if "itemid" in df.columns:
        df["itemid"] = pd.to_numeric(df["itemid"], errors="coerce").astype("Int64")
    if "property" in df.columns:
        df["property"] = df["property"].astype(str).str.lower().str.strip()
    return df


def find_dataset_files(data_dir: str | Path) -> dict[str, Path | None]:
    """Find expected files in a raw data directory."""
    data_dir = Path(data_dir)
    events = data_dir / "events.csv"
    category_tree = data_dir / "category_tree.csv"
    item_properties = data_dir / "item_properties.csv"
    if not item_properties.exists():
        prop_files = _find_item_property_files(data_dir)
        item_properties = prop_files[0] if prop_files else item_properties
    return {
        "events": events if events.exists() else None,
        "category_tree": category_tree if category_tree.exists() else None,
        "item_properties": item_properties if item_properties.exists() else None,
    }
