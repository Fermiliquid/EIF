"""Synthetic tests for resumable building and single-file consolidation."""
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from eif.store import FeatureStore
from scripts.build_feature_panel import build_daily_files, consolidate


def test_synthetic():
    panel = pd.DataFrame({
        "date": [20170103, 20170103, 20170104, 20170105],
        "wind_code": ["000001.SZ", "600519.SH", "600519.SH", "000001.SZ"],
        "F04": [0.0, 0.02, -0.01, 0.03],
        "F09": [np.nan, 0.10, np.nan, 0.20],
    })
    counts = {20170103: 2, 20170104: 1, 20170105: 1}
    dates = list(counts)

    class SyntheticEngine:
        def __init__(self):
            self.calls = []

        def compute(self, dates):
            self.calls.append(list(dates))
            return panel[panel.date.isin(dates)].copy()

    with TemporaryDirectory() as folder, duckdb.connect() as con:
        store = FeatureStore(folder, source_id="synthetic", feature_ids=["F04", "F09"])
        con.register("source_panel", panel)
        con.execute("CREATE VIEW equity_daily_primitives AS SELECT * FROM source_panel")
        engine = SyntheticEngine()
        store.write(panel[panel.date == dates[0]])
        output = Path(folder) / "features_all.parquet"

        # Do not publish an incomplete combined file.
        with pytest.raises(ValueError):
            consolidate(store, counts, output, con)
        assert not output.exists()

        # Resume only unfinished dates; rerunning needs no feature calculation.
        build_daily_files(engine, store, dates, batch_size=1)
        assert engine.calls == [[20170104], [20170105]]
        build_daily_files(engine, store, dates, batch_size=1)
        assert len(engine.calls) == 2
        consolidate(store, counts, output, con)

        parquet = pq.ParquetFile(output)
        assert parquet.metadata.num_row_groups == 3
        assert parquet.schema_arrow.metadata[b"eif_metadata"] == (
            store.path / "metadata.json").read_bytes()
        restored = parquet.read().to_pandas()
        pd.testing.assert_frame_equal(restored, panel, check_dtype=False, check_exact=True)
        assert parquet.read_row_group(0)["F09"].null_count == 1
        parquet.close()

        # Same number of rows, but a wrong stock identifier: must not pass.
        original_bytes = output.read_bytes()
        bad = panel[panel.date == dates[1]].copy()
        bad["wind_code"] = "000002.SZ"
        store.write(bad, overwrite=True)
        with pytest.raises(ValueError):
            consolidate(store, counts, output, con)
        assert output.read_bytes() == original_bytes
        assert not list(Path(folder).glob("*.tmp"))

    print("Synthetic full-history generation and consolidation: PASS")


if __name__ == "__main__":
    test_synthetic()
