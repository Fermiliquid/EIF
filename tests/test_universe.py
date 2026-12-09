from eif.universe import register_equity_view
from eif.catalog import DataCatalog
from eif.feature_registry import FeatureRegistry
from pathlib import Path 

ROOT = Path(__file__).resolve().parents[1]

registry = FeatureRegistry()

catalog = DataCatalog(ROOT)

catalog.register()
con = catalog.con
register_equity_view(con)

df = con.execute("""
    SELECT 
        COUNT(*) AS n_rows,
        COUNT(DISTINCT wind_code) AS n_securities,
        COUNT(DISTINCT date) AS n_dates
    FROM equity_daily_primitives
""").df()


print(df.to_string(index=False))

