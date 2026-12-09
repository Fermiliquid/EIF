import pandas as pd
from pathlib import Path
from eif.engine import FeatureEngine
from eif.engine_minimal import (
    FeatureEngine as MinimalEngine
)
from eif.feature_registry import FeatureRegistry
from eif.catalog import DataCatalog

ROOT = Path(__file__).resolve().parents[1]

registry = FeatureRegistry()

catalog = DataCatalog(ROOT)

catalog.register()
catalog.register_benchmark()
con = catalog.con


minimal = MinimalEngine(catalog.con)
production = FeatureEngine(catalog.con)

df_minimal = minimal.compute(20261029)

df_production = production.compute(
    dates=[20261029]
)

pd.testing.assert_frame_equal(
    df_minimal,
    df_production,
    check_dtype=False,
    rtol=1e-7,
    atol=1e-10,
)

print("Numerical reconciliation: PASS")