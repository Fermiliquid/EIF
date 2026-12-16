import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

data_path = ROOT / "data/h10/raven/v1/panel.parquet"

data = pd.read_parquet(data_path)
print(data.info())

