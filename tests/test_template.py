import pandas as pd
import duckdb 
from eif.catalog import DataCatalog
from eif.feature_registry import FeatureRegistry
from eif.universe import register_equity_view
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

registry = FeatureRegistry()

catalog = DataCatalog(ROOT)


catalog.register()
con = catalog.con
register_equity_view(con)

df_info = con.execute(
    """
    DESCRIBE SELECT *
    FROM spread_distribution
    """
).df()

print(df_info)


df = con.execute("""
    SELECT *
    FROM spread_distribution
    WHERE wind_code IN ('600962.SH', '600965.SH', '600967.SH')
      AND date = 20170103
    ORDER BY wind_code, spread
""").df()

# Normalize spread for each company
for ticker, group in df.groupby("wind_code"):

    mean_spread = np.average(
        group["spread"],
        weights=group["observed_seconds"]
    )

    df.loc[group.index, "normalized_spread"] = (
        group["spread"] / mean_spread
    )

# Common bins for all companies
bins = np.linspace(
    0,
    df["normalized_spread"].max(),
    41
)

plt.figure(figsize=(8, 5))

for ticker, group in df.groupby("wind_code"):

    plt.hist(
        group["normalized_spread"],
        bins=bins,
        weights=group["observed_seconds"],
        density=True,
        histtype="step",
        linewidth=2.0,
        alpha=0.7,
        label=ticker
    )

plt.axvline(1, color="black", linestyle="--", alpha=0.6)

plt.xlabel("Normalized Spread")
plt.ylabel("Probability Density")
plt.title("Normalized Time-Weighted Spread Distribution")
plt.legend()
plt.grid(alpha=0.15)

plt.tight_layout()
plt.savefig(ROOT / "figure.jpg", dpi=400)