import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

data_path = ROOT / "data/features/v1/features_all.parquet"

data = pd.read_parquet(data_path)
print(data.info())

dates = data['date'].unique()
dates = pd.to_datetime(dates, format="%Y%m%d")
summary = (
    pd.DataFrame({"date": dates})
    .groupby(dates.year)
    .agg(
        start_date=("date", "min"),
        end_date=("date", "max"),
        num_days=("date", "count")
    )
)

print(summary)