"""Persist daily EIF feature panels as Parquet files (single writer)."""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from eif.engine import ACTIVE_FEATURE_IDS

KEYS = ["date", "wind_code"]


class FeatureStore:
    def __init__(self, path, *, source_id, feature_ids=ACTIVE_FEATURE_IDS,
                 engine_options=None):
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("Provide a nonempty source identifier")
        self.path = Path(path)
        self.feature_ids = list(feature_ids)
        self.columns = KEYS + self.feature_ids
        if (not self.feature_ids or len(set(self.feature_ids)) != len(self.feature_ids)
                or not set(self.feature_ids) <= set(ACTIVE_FEATURE_IDS)):
            raise ValueError("Expected unique active feature IDs")

        self.schema = pa.schema([
            ("date", pa.int32()), ("wind_code", pa.string()),
            *[(fid, pa.float64()) for fid in self.feature_ids],
        ])
        # One configuration per folder. source_id is a user-supplied provenance label.
        metadata = {
            "format_version": 1,
            "source_id": source_id,
            "feature_ids": self.feature_ids,
            "engine_options": engine_options if engine_options is not None else {
                "prev_close_verified": True,
                "volume_to_shares": 1.0,
                "notional_to_cny": 1.0,
            },
        }
        self.path.mkdir(parents=True, exist_ok=True)
        manifest = self.path / "metadata.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != metadata:
                raise ValueError("Incompatible store configuration; use a new folder")
        else:
            if any(self.path.glob("date=*.parquet")):
                raise ValueError("Existing feature files have no metadata.json")
            temp = manifest.with_suffix(".json.tmp")
            temp.write_text(json.dumps(metadata, indent=2) + "\n")
            temp.replace(manifest)

    def available_dates(self):
        return sorted(int(p.stem.split("=")[1])
                      for p in self.path.glob("date=*.parquet"))

    def write(self, panel: pd.DataFrame, *, overwrite=False):
        """Write one complete cross-section per date; return written paths."""
        if panel.empty or list(panel.columns) != self.columns:
            raise ValueError("Empty panel or unexpected columns/order")
        if panel[KEYS].isna().any().any() or panel.duplicated(KEYS).any():
            raise ValueError("Missing or duplicate stock-date keys")
        if not pd.api.types.is_integer_dtype(panel["date"]):
            raise ValueError("date must contain integer YYYYMMDD values")
        if not panel[self.feature_ids].dtypes.eq("float64").all():
            raise ValueError("Feature columns must be float64")
        if np.isinf(panel[self.feature_ids].to_numpy()).any():
            raise ValueError("Infinite features: clean them in FeatureEngine")

        dates = sorted(panel["date"].unique())
        paths = [self.path / f"date={d}.parquet" for d in dates]
        for date, path in zip(dates, paths):
            if len(str(date)) != 8:
                raise ValueError(f"Invalid date: {date}")
            datetime.strptime(str(date), "%Y%m%d")
            if path.exists() and not overwrite:
                raise FileExistsError(path)

        # Convert each daily panel to the fixed storage schema.
        for date, path in zip(dates, paths):
            day = (panel.loc[panel["date"] == date].sort_values(KEYS)
                   .astype({"date": "int32"}))
            table = pa.Table.from_pandas(day, schema=self.schema, preserve_index=False)
            temp = path.with_suffix(".parquet.tmp")
            try:
                pq.write_table(table, temp, compression="zstd")
                temp.replace(path)  # publish only after the write succeeds
            finally:
                temp.unlink(missing_ok=True)
        return paths

    def read(self, start_date, end_date, feature_ids=None):
        """Read existing dates in the inclusive range, optionally selected columns."""
        features = self.feature_ids if feature_ids is None else list(feature_ids)
        if len(set(features)) != len(features) or not set(features) <= set(self.feature_ids):
            raise ValueError("Expected unique stored feature IDs")
        dates = [d for d in self.available_dates() if start_date <= d <= end_date]
        if not dates:
            raise ValueError("No stored dates in requested range")

        frames = []
        for date in dates:
            path = self.path / f"date={date}.parquet"
            parquet = pq.ParquetFile(path)
            if not parquet.schema_arrow.remove_metadata().equals(self.schema):
                raise ValueError(f"Unexpected Parquet schema: {path}")
            frames.append(parquet.read(columns=KEYS + features).to_pandas())
        return (pd.concat(frames, ignore_index=True)[KEYS + features]
                .sort_values(KEYS).reset_index(drop=True))
