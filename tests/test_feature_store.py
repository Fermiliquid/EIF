"""Storage-only synthetic tests and optional real FeatureEngine round trip."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from eif.engine import ACTIVE_FEATURE_IDS
from eif.store import FeatureStore


def test_synthetic():
    features = ["F04", "F09", "F36"]
    panel = pd.DataFrame({
        "date": [20261030, 20261029, 20261029],
        "wind_code": ["600519.SH", "000001.SZ", "600519.SH"],
        "F04": [0.02, -0.01, 0.00],
        "F09": [0.10, np.nan, 0.12],
        "F36": [np.nan, 0.0, 0.3],
    })
    expected = panel.sort_values(["date", "wind_code"]).reset_index(drop=True)

    with TemporaryDirectory() as folder:
        store = FeatureStore(folder, source_id="synthetic", feature_ids=features)
        assert store.available_dates() == []
        paths = store.write(panel)
        assert len(paths) == 2
        assert store.available_dates() == [20261029, 20261030]

        # Exact values, row order, NaN mask, and explicit physical schema.
        restored = store.read(20261029, 20261030)
        pd.testing.assert_frame_equal(restored, expected, check_dtype=False, check_exact=True)
        assert str(restored.date.dtype) == "int32"
        assert restored[features].dtypes.eq("float64").all()
        table = pq.ParquetFile(paths[0]).read()
        assert table["F09"].null_count == 1
        assert table["F36"].null_count == 0
        assert table.schema.remove_metadata().equals(store.schema)
        assert restored.loc[restored.wind_code == "000001.SZ", "F36"].iloc[0] == 0.0

        # Range and column projection, including requested column order.
        subset = store.read(20261029, 20261029, ["F36", "F04"])
        expected_subset = expected.loc[expected.date == 20261029,
                                       ["date", "wind_code", "F36", "F04"]]
        pd.testing.assert_frame_equal(subset, expected_subset.reset_index(drop=True),
                                      check_dtype=False, check_exact=True)
        with pytest.raises(ValueError):
            store.read(20261001, 20261002)
        with pytest.raises(ValueError):
            store.read(20261029, 20261030, ["F25"])

        # Protect existing data and allow an explicit replacement.
        with pytest.raises(FileExistsError):
            store.write(panel)
        pd.testing.assert_frame_equal(store.read(20261029, 20261030), expected,
                                      check_dtype=False, check_exact=True)
        updated = panel.copy()
        updated.loc[updated.date == 20261030, "F04"] = 0.05
        store.write(updated.loc[updated.date == 20261030], overwrite=True)
        assert store.read(20261030, 20261030).F04.iloc[0] == 0.05
        # A failed write must leave the previously published file unchanged.
        def fail_write(table, path, **kwargs):
            Path(path).write_bytes(b"incomplete")
            raise OSError("simulated interruption")

        with patch("eif.store.pq.write_table", side_effect=fail_write):
            with pytest.raises(OSError):
                store.write(panel.loc[panel.date == 20261030], overwrite=True)
        assert store.read(20261030, 20261030).F04.iloc[0] == 0.05
        assert not list(Path(folder).glob("*.tmp"))

        # Reject the main integrity failures at the storage boundary.
        with pytest.raises(ValueError):
            store.write(pd.concat([panel, panel]), overwrite=True)
        with pytest.raises(ValueError):
            store.write(panel.drop(columns="F09"), overwrite=True)
        bad = panel.copy()
        bad.loc[0, "wind_code"] = None
        with pytest.raises(ValueError):
            store.write(bad, overwrite=True)
        bad = panel.copy()
        bad.loc[0, "F04"] = np.inf
        with pytest.raises(ValueError):
            store.write(bad, overwrite=True)
        with pytest.raises(ValueError):
            FeatureStore(folder, source_id="different-source", feature_ids=features)
        with pytest.raises(ValueError):
            FeatureStore(folder, source_id="synthetic", feature_ids=["F04"])
        with pytest.raises(ValueError):
            FeatureStore(folder, source_id="synthetic", feature_ids=features,
                         engine_options={"notional_to_cny": 100.0})

        reopened = FeatureStore(folder, source_id="synthetic", feature_ids=features)
        assert reopened.available_dates() == [20261029, 20261030]

    print("Synthetic FeatureStore: PASS")


def run_real_roundtrip():
    from eif.catalog import DataCatalog
    from eif.engine import FeatureEngine

    catalog = DataCatalog(Path(__file__).resolve().parents[1])
    try:
        catalog.register()
        catalog.register_benchmark()
        engine = FeatureEngine(catalog.con)
        dates = [20261029, 20261030]
        panel = engine.compute(dates=dates)
        assert panel.shape == (10429, 59)

        # Test files are isolated from the permanent research store.
        with TemporaryDirectory() as folder:
            store = FeatureStore(folder, source_id="real-integration-test",
                                 engine_options=engine.daily_options)
            paths = store.write(panel)
            restored = store.read(*dates)
            pd.testing.assert_frame_equal(restored, panel, check_dtype=False,
                                          check_exact=True)
            pd.testing.assert_frame_equal(restored.isna(), panel.isna())
            assert not restored.duplicated(["date", "wind_code"]).any()
            assert list(restored.columns) == ["date", "wind_code", *ACTIVE_FEATURE_IDS]
            print("Shape:", restored.shape)
            print("Missing feature cells:", restored[list(ACTIVE_FEATURE_IDS)].isna().sum().sum())
            for path in paths:
                print(path.name, f"{path.stat().st_size / 1024**2:.3f} MiB")

    finally:
        catalog.close()

    print("Real-data FeatureStore round trip: PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true")
    args = parser.parse_args()
    test_synthetic()
    if args.real:
        run_real_roundtrip()
