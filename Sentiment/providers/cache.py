"""Parquet cache for vendor series.

Keep the cache on a local unsynced path. OneDrive-backed paths corrupt on
concurrent write.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from typing import Dict, List, Optional

import pandas as pd

from .base import SeriesSpec


class SeriesCache:
    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)
        self._meta_path = os.path.join(self.root, "_manifest.json")

    def path_for(self, spec: SeriesSpec) -> str:
        return os.path.join(self.root, f"{spec.key}.parquet")

    def read(self, spec: SeriesSpec) -> Optional[pd.Series]:
        path = self.path_for(spec)
        if not os.path.exists(path):
            return None
        try:
            df = pd.read_parquet(path)
        except Exception:
            return None
        if df.empty or "value" not in df.columns:
            return None
        s = df.set_index("date")["value"]
        s.index = pd.to_datetime(s.index)
        return s.sort_index()

    def write(self, spec: SeriesSpec, series: pd.Series) -> None:
        if series.empty:
            return
        df = pd.DataFrame({"date": pd.to_datetime(series.index), "value": series.values})
        df = df.drop_duplicates(subset="date", keep="last").sort_values("date")
        df.to_parquet(self.path_for(spec), index=False)

    def merge(self, spec: SeriesSpec, fresh: pd.Series) -> pd.Series:
        existing = self.read(spec)
        if existing is None or existing.empty:
            combined = fresh
        elif fresh.empty:
            combined = existing
        else:
            combined = pd.concat([existing, fresh])
            combined = combined[~combined.index.duplicated(keep="last")].sort_index()
        self.write(spec, combined)
        return combined

    def last_date(self, spec: SeriesSpec) -> Optional[dt.date]:
        s = self.read(spec)
        if s is None or s.empty:
            return None
        return s.index[-1].date()

    def update_manifest(self, entries: List[Dict[str, object]]) -> None:
        payload = {"updated": dt.datetime.now().isoformat(timespec="seconds"), "series": entries}
        with open(self._meta_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, default=str)

    def manifest(self) -> Dict[str, object]:
        if not os.path.exists(self._meta_path):
            return {}
        try:
            with open(self._meta_path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            return {}
