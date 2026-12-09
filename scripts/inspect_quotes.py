
from pathlib import Path
import pandas as pd
import duckdb
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download


REPO = "venvoo/china-a-share-l2-level2-limit-order-book-tick-data"
DATE = "20260828"

# Get the repository revision for reproducibility.
revision = HfApi().dataset_info(REPO).sha

# Download only the quote file for one trading day.
file_path = Path(
    hf_hub_download(
        repo_id=REPO,
        filename=f"{DATE}/行情.parquet",
        repo_type="dataset",
        revision=revision,
        local_dir="data/raw",
    )
)

print("Repository revision:", revision)
print("Downloaded file:", file_path)
print(f"File size: {file_path.stat().st_size / 1024**3:.2f} GiB")


# 1. Inspect Parquet metadata.
parquet = pq.ParquetFile(file_path)

print("\n=== METADATA ===")
print("Number of rows:", parquet.metadata.num_rows)
print("Number of columns:", len(parquet.schema_arrow))
print("Number of row groups:", parquet.metadata.num_row_groups)

# 2. Inspect the column names and types.
print("\n=== SCHEMA ===")
print(parquet.schema_arrow)


# 3. Inspect the first 10 records without loading the full file.
con = duckdb.connect()

print("\n=== FIRST 10 ROWS ===")
df = con.execute("""
    SELECT
        wind_code,
        date,
        time,
        price,
        open,
        high,
        low,
        prev_close,
        cum_volume,
        cum_amount,
        bid_px1,
        ask_px1,
        bid_vol1,
        ask_vol1
    FROM read_parquet(?)
    LIMIT 10
""", [str(file_path)]).df()

print(df.to_string(index=False))

tickers = con.execute(
    """
    SELECT DISTINCT wind_code,
    FROM read_parquet(?)
""", [str(file_path)]
).df()

print(f"There are {tickers.shape[0]} tickers in total.")

print("\n=== OCHLV ===")
stock = con.execute("""
    SELECT
        wind_code,
        date,
        ARG_MIN(NULLIF(open, 0), time) / 10000.0 AS open_cny,
        MAX(NULLIF(high, 0)) / 10000.0 AS high_cny,
        MIN(NULLIF(low, 0)) / 10000.0 AS low_cny,
        ARG_MAX(NULLIF(price, 0), time) / 10000.0 AS close_cny,
        MAX(cum_volume) AS total_volume
    FROM read_parquet(?)
    WHERE wind_code = '600519.SH'
    GROUP BY wind_code, date
    ORDER BY date
""", [str(file_path)]).df()


print(stock)


