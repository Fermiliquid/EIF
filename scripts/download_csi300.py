import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import akshare as ak
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from eif.catalog import DataCatalog


# ==================================================
# 1. Configuration
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

SYMBOL = "sh000300"

OUTPUT_PATH = (
    ROOT / "data/reference/csi300_daily.parquet"
)

SOURCE = "Sina Finance via AKShare"


# ==================================================
# 2. Existing EIF trading calendar
# ==================================================

def get_eif_dates() -> set[int]:

    catalog = DataCatalog(ROOT)

    try:

        catalog.register()

        rows = catalog.con.execute("""
            SELECT DISTINCT date
            FROM daily_primitives
            WHERE date IS NOT NULL
            ORDER BY date
        """).fetchall()

        dates = {int(row[0]) for row in rows}

        if not dates:
            raise ValueError("EIF trading calendar is empty")

        return dates

    finally:

        catalog.close()


# ==================================================
# 3. Download historical index data
# ==================================================

def download_csi300() -> pd.DataFrame:

    print(f"Downloading {SYMBOL} from {SOURCE}")

    raw = ak.index_zh_daily_sina(
        symbol=SYMBOL
    )

    if raw is None or raw.empty:
        raise ValueError("Empty benchmark response")

    required_columns = {"date", "close"}

    if not required_columns.issubset(raw.columns):

        raise ValueError(
            f"Unexpected source schema: {raw.columns.tolist()}"
        )

    print(f"Downloaded {len(raw):,} observations")

    return raw


# ==================================================
# 4. Normalize and validate
# ==================================================

def normalize_data(
    raw: pd.DataFrame,
    end_date: int,
) -> pd.DataFrame:

    df = raw[["date", "close"]].copy()

    parsed_dates = pd.to_datetime(
        df["date"],
        errors="raise",
    )

    if parsed_dates.isna().any():
        raise ValueError("Missing benchmark dates")

    df["date"] = (
        parsed_dates
        .dt.strftime("%Y%m%d")
        .astype("int32")
    )

    df["index_close"] = pd.to_numeric(
        df["close"],
        errors="raise",
    ).astype("float64")

    df = df[["date", "index_close"]]

    # Preserve historical observations before the EIF
    # start date, but exclude observations after its end.
    df = (
        df.loc[df["date"] <= end_date]
        .sort_values("date")
        .reset_index(drop=True)
    )

    if df.empty:
        raise ValueError("No benchmark history available")

    if df["date"].duplicated().any():
        raise ValueError("Duplicate benchmark dates")

    if not np.isfinite(df["index_close"]).all():
        raise ValueError("Nonfinite benchmark prices")

    if not (df["index_close"] > 0).all():
        raise ValueError("Nonpositive benchmark prices")

    return df


# ==================================================
# 5. Calendar and data quality audit
# ==================================================

def audit_data(
    df: pd.DataFrame,
    eif_dates: set[int],
) -> dict:

    start_date = min(eif_dates)
    end_date = max(eif_dates)

    benchmark_dates = set(
        df.loc[
            df["date"].between(start_date, end_date),
            "date",
        ]
    )

    matched = eif_dates & benchmark_dates
    missing = sorted(eif_dates - benchmark_dates)
    extra = sorted(benchmark_dates - eif_dates)

    coverage = len(matched) / len(eif_dates)

    if not matched:
        raise ValueError(
            "No overlap between benchmark and EIF dates"
        )

    print("\n" + "=" * 70)
    print("CSI 300 DATA AUDIT")
    print("=" * 70)

    print(f"Source             : {SOURCE}")
    print(f"AKShare version    : {ak.__version__}")

    print(f"EIF start date     : {start_date}")
    print(f"EIF end date       : {end_date}")

    print(f"Benchmark start    : {df['date'].min()}")
    print(f"Benchmark end      : {df['date'].max()}")

    print(f"Stored rows        : {len(df):,}")
    print(f"EIF sessions       : {len(eif_dates):,}")
    print(f"Matched sessions   : {len(matched):,}")
    print(f"Missing sessions   : {len(missing):,}")
    print(f"Extra sessions     : {len(extra):,}")
    print(f"Calendar coverage  : {coverage:.4%}")

    print("\nMissing benchmark dates:")
    print(missing[:30])

    print("\nExtra benchmark dates:")
    print(extra[:30])

    print("\nFirst five observations:")
    print(df.head().to_string(index=False))

    print("\nLast five observations:")
    print(df.tail().to_string(index=False))

    # Diagnostic only: do not silently remove extremes.
    returns = np.log(df["index_close"]).diff()

    print("\nDaily log-return summary:")
    print(returns.describe().to_string())

    return {
        "eif_start_date": start_date,
        "eif_end_date": end_date,
        "matched_sessions": len(matched),
        "coverage": coverage,
        "missing_dates": missing,
        "extra_dates": extra,
    }


# ==================================================
# 6. Save Parquet with provenance metadata
# ==================================================

def save_data(
    df: pd.DataFrame,
    audit: dict,
):

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    schema = pa.schema([
        ("date", pa.int32()),
        ("index_close", pa.float64()),
    ])

    table = pa.Table.from_pandas(
        df,
        schema=schema,
        preserve_index=False,
    )

    metadata = dict(table.schema.metadata or {})

    metadata.update({
        b"dataset": b"CSI 300 daily price index",
        b"symbol": SYMBOL.encode(),
        b"source": SOURCE.encode(),
        b"akshare_version": ak.__version__.encode(),
        b"downloaded_at_utc": (
            datetime.now(timezone.utc)
            .isoformat()
            .encode()
        ),
        b"calendar_audit": json.dumps(
            audit
        ).encode(),
    })

    table = table.replace_schema_metadata(metadata)

    # Write to a temporary file first.
    # Do not overwrite the target until validation passes.
    temp_path = OUTPUT_PATH.with_suffix(".parquet.tmp")

    try:

        pq.write_table(
            table,
            temp_path,
            compression="zstd",
        )

        restored = pq.read_table(temp_path)

        if not restored.equals(table):
            raise ValueError(
                "Parquet round-trip validation failed"
            )

        temp_path.replace(OUTPUT_PATH)

    finally:

        if temp_path.exists():
            temp_path.unlink()

    print("\n" + "=" * 70)
    print("DOWNLOAD COMPLETE")
    print("=" * 70)

    print(f"Saved to : {OUTPUT_PATH}")
    print(f"Rows     : {len(df):,}")
    print(f"Size     : {OUTPUT_PATH.stat().st_size / 1024:.2f} KiB")


# ==================================================
# 7. Main pipeline
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description="Download CSI 300 benchmark history"
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing benchmark dataset",
    )

    args = parser.parse_args()

    if OUTPUT_PATH.exists() and not args.overwrite:

        print(f"Dataset already exists: {OUTPUT_PATH}")
        print("Use --overwrite to download it again.")

        return

    eif_dates = get_eif_dates()

    raw = download_csi300()

    df = normalize_data(
        raw,
        end_date=max(eif_dates),
    )

    audit = audit_data(df, eif_dates)

    save_data(df, audit)


if __name__ == "__main__":

    main()