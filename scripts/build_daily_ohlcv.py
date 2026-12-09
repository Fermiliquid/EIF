import pandas as pd 
from pathlib import Path 
import duckdb 
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from typing import List
from tqdm import tqdm 
from duckdb import DuckDBPyConnection

REPO = "venvoo/china-a-share-l2-level2-limit-order-book-tick-data"

DATE_START = 20170101
DATE_END = 20270101
ROOT = Path("data")
DAILY = ROOT / "daily" / "primitive"
FIVE_MIN = ROOT / "intraday" / "5min"
SPREAD_HIST = ROOT / "intraday" / "spread_distribution"

for directory in (DAILY, FIVE_MIN, SPREAD_HIST):
    directory.mkdir(parents=True, exist_ok=True)


# ---------- Discover trading dates ----------
def trading_dates(api: HfApi, revision: str) -> List[int]:
    files = api.list_repo_files(
        repo_id=REPO,
        repo_type="dataset"
    )

    return sorted({
        int(path.split("/")[0])
        for path in files
        if path.endswith("/行情.parquet")
        and path.split("/")[0].isdigit()
        and DATE_START <= int(path.split("/")[0]) < DATE_END
    })




# ----------- Connection --------------
def connect_hf() -> DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("INSTALL httpfs")
    con.execute("LOAD httpfs")
    con.execute("""
        CREATE SECRET hf_token (
            TYPE HUGGINGFACE,
            PROVIDER credential_chain
        )
    """)
    con.execute("SET temp_directory = 'data/duckdb_tmp")
    return con


def parquet_write(con: DuckDBPyConnection, table: str, path: Path) -> None:
    # Paths are constructed locally from the fixed output directories and integer date.
    con.execute(f"COPY (SELECT * FROM {table}) TO '{path.as_posix()}' "
                "(FORMAT PARQUET, COMPRESSION ZSTD)")


# ---------- Extract primitive data for each date ----------
def extract_ohlcv(date: int, con: DuckDBPyConnection) -> pd.DataFrame:


    url = f"hf://datasets/{REPO}/{date}/行情.parquet"


    df = con.execute("""
        SELECT
            date,
            wind_code,

            ARG_MIN(NULLIF(open, 0), time) / 10000.0 AS open,
            MAX(NULLIF(high, 0)) / 10000.0 AS high,
            MIN(NULLIF(low, 0)) / 10000.0 AS low,
            ARG_MAX(NULLIF(price, 0), time) / 10000.0 AS close,
            ARG_MAX(cum_volume, time) AS volume,
            ARG_MAX(cum_amount, time) AS notional,
            ANY_VALUE(prev_close) / 10000.0 AS prev_close
        FROM read_parquet(?)
        GROUP BY date, wind_code
        ORDER BY wind_code
    """, [url]).df()


    return df




if __name__ == "__main__":
    api = HfApi()
    revision = api.dataset_info(REPO).sha
    dates = trading_dates(api, revision=revision)
    print(f"Found {len(dates)} trading dates between {DATE_START} and {DATE_END}.")

    con = connect_hf()

    data = []
    for date in tqdm(dates, desc="Extracting OHLCV", unit="day"):
        df_ohlcv = extract_ohlcv(date, con)
        data.append(df_ohlcv)

    data = pd.concat(data, ignore_index=True)
    data = data.sort_values(
        ["wind_code", "date"]
    ).reset_index(drop=True)
    
    data.to_parquet(OUTPUT_DIR / f"ohlcv_{DATE_START}_{DATE_END}.parquet", index=False)
    