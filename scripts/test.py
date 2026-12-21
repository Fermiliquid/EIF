from datetime import date

import pandas as pd
from pathlib import Path
from itertools import islice
ROOT = Path(__file__).resolve().parents[1]

data_path = ROOT / "data/h10/ridge/v1/panel.parquet"

data = pd.read_parquet(data_path)
print(data.info())
cols = ["date", "wind_code", 'split',"target_date", "y_train", "y_fwd_10d", 'is_tradable_entry', 'is_valid_target',"is_eligible_sample"]

data = data[cols].sort_values(["wind_code", "date"]).groupby(["wind_code"])


for wind_code, group in islice(data, 1):
    print(f"\nStock: {wind_code}")
    print(group.head(20).to_string(index=False))
    print("...")
    print(group.tail(20).to_string(index=False))