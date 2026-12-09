import argparse
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

from huggingface_hub import HfApi, hf_hub_download

from eif.catalog import DataCatalog
from eif.universe import register_equity_view


# ==================================================
# 1. Configuration
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

REPO_ID = "ellendan/a-share-prices"

RAW_DIR = ROOT / "data/raw/reference/a-share-prices"

OUTPUT_PATH = (
    ROOT / "data/reference/free_float_daily.parquet"
)

SHARE_SCALE = 10_000.0


# ==================================================
# 2. Check source coverage before downloading
# ==================================================

def probe_source(con):

    start_date, end_date = con.execute("""
        SELECT MIN(date), MAX(date)
        FROM daily_primitives
    """).fetchone()

    info = HfApi().dataset_info(REPO_ID)
    revision = info.sha

    marker_path = hf_hub_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        filename=".last_update_date",
        revision=revision,
        local_dir=RAW_DIR,
    )

    marker = Path(marker_path).read_text().strip()

    source_end = int(
        datetime.strptime(
            marker.replace("-", ""),
            "%Y%m%d",
        ).strftime("%Y%m%d")
    )

    print("\n=== SOURCE INVENTORY ===")

    print("Repository       :", REPO_ID)
    print("Revision         :", revision)
    print("EIF start        :", start_date)
    print("EIF end          :", end_date)
    print("Source update    :", source_end)

    if source_end < end_date:

        print(
            "WARNING: Source may not cover "
            "the entire EIF period."
        )

    return revision, source_end, end_date


# ==================================================
# 3. Download source CSV
# ==================================================

def download_source(revision):

    path = hf_hub_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        filename="all-prices.csv",
        revision=revision,
        local_dir=RAW_DIR,
    )

    path = Path(path)

    print("\nDownload complete")
    print("Path:", path)
    print(
        "Size (GiB):",
        path.stat().st_size / 1024**3,
    )

    return path


# ==================================================
# 4. Extract and normalize historical free float
# ==================================================

def prepare_data(con, path):

    con.read_csv(
        str(path),
        header=True,
        all_varchar=True,
    ).create_view(
        "raw_share_data",
        replace=True,
    )

    con.execute(f"""
        CREATE TEMP TABLE free_float_candidate AS

        WITH normalized AS (

            SELECT

                TRY_CAST(
                    REPLACE(TRIM(date), '-', '')
                    AS INTEGER
                ) AS date,

                UPPER(TRIM(code)) AS wind_code,

                TRY_CAST(free_share AS DOUBLE)
                    * {SHARE_SCALE} AS shares,

                TRY_CAST(turnover_rate_f AS DOUBLE)
                    AS source_turnover_pct

            FROM raw_share_data

        )

        SELECT
            n.date,
            n.wind_code,

            CASE WHEN shares > 0
                      AND ISFINITE(shares)
                 THEN shares
            END AS free_float_shares,

            source_turnover_pct

        FROM normalized AS n

        INNER JOIN (
            SELECT DISTINCT date
            FROM daily_primitives
        ) AS c USING (date)

        WHERE RIGHT(wind_code, 3) IN ('.SH', '.SZ')
    """)

    n_rows, n_valid, n_dates = con.execute("""
        SELECT
            COUNT(*),
            COUNT(free_float_shares),
            COUNT(DISTINCT date)
        FROM free_float_candidate
    """).fetchone()

    if n_rows == 0 or n_valid == 0:

        raise ValueError("No valid free-float data")

    duplicates = con.execute("""
        SELECT COUNT(*)

        FROM (
            SELECT date, wind_code
            FROM free_float_candidate
            GROUP BY date, wind_code
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]

    if duplicates:

        raise ValueError(
            f"Duplicate stock-date keys: {duplicates}"
        )

    print("\n=== NORMALIZED DATA ===")
    print("Rows          :", n_rows)
    print("Valid shares  :", n_valid)
    print("Invalid shares:", n_rows - n_valid)
    print("Trading dates :", n_dates)


# ==================================================
# 5. Audit against existing EIF data
# ==================================================

def audit_data(con):

    con.execute("""
        CREATE TEMP TABLE float_coverage AS

        SELECT
            p.date,

            COUNT(*) AS n_equities,

            COUNT(f.free_float_shares)
                AS n_matched,

            SUM(
                CASE WHEN p.volume >= 0
                          AND ISFINITE(p.volume)
                     THEN p.volume
                END
            ) AS total_volume,

            SUM(
                CASE WHEN f.free_float_shares IS NOT NULL
                          AND p.volume >= 0
                          AND ISFINITE(p.volume)
                     THEN p.volume
                END
            ) AS matched_volume

        FROM equity_daily_primitives AS p

        LEFT JOIN free_float_candidate AS f
            USING (date, wind_code)

        GROUP BY p.date
    """)

    print("\n=== ANNUAL FREE-FLOAT COVERAGE ===")

    print(con.execute("""
        SELECT
            date // 10000 AS year,

            SUM(n_equities) AS equity_rows,

            SUM(n_matched) AS matched_rows,

            ROUND(
                100.0 * SUM(n_matched)
                / SUM(n_equities),
                4
            ) AS coverage_pct,

            ROUND(
                100.0 * SUM(matched_volume)
                / NULLIF(SUM(total_volume), 0),
                4
            ) AS volume_coverage_pct

        FROM float_coverage

        GROUP BY year
        ORDER BY year
    """).df().to_string(index=False))

    print("\n=== LOWEST DAILY COVERAGE ===")

    print(con.execute("""
        SELECT
            date,
            n_equities,
            n_matched,

            ROUND(
                100.0 * n_matched / n_equities,
                4
            ) AS coverage_pct

        FROM float_coverage

        ORDER BY coverage_pct, date
        LIMIT 15
    """).df().to_string(index=False))

    missing = con.execute("""
        SELECT date
        FROM float_coverage
        WHERE n_matched = 0
        ORDER BY date
    """).fetchall()

    print("\n=== MISSING SESSIONS ===")
    print("Count:", len(missing))
    print("Dates:", [r[0] for r in missing[:30]])

    print("\n=== TURNOVER CONSISTENCY ===")

    print(con.execute("""
        WITH comparison AS (

            SELECT

                100.0 * p.volume
                    / f.free_float_shares
                    AS calculated_pct,

                f.source_turnover_pct AS source_pct

            FROM equity_daily_primitives AS p

            INNER JOIN free_float_candidate AS f
                USING (date, wind_code)

            WHERE f.free_float_shares > 0
              AND p.volume >= 0
              AND ISFINITE(p.volume)
              AND f.source_turnover_pct >= 0
              AND ISFINITE(f.source_turnover_pct)

        )

        SELECT
            COUNT(*) AS comparable_rows,

            MEDIAN(calculated_pct)
                AS median_calculated_pct,

            MEDIAN(source_pct)
                AS median_source_pct,

            MEDIAN(
                ABS(calculated_pct - source_pct)
            ) AS median_abs_error_pp,

            QUANTILE_CONT(
                ABS(calculated_pct - source_pct),
                0.95
            ) AS p95_abs_error_pp

        FROM comparison
    """).df().to_string(index=False))

    print("\n=== SAMPLE FREE-FLOAT OBSERVATIONS ===")

    print(con.execute("""
        SELECT
            date,
            wind_code,
            free_float_shares

        FROM free_float_candidate

        WHERE wind_code = '600519.SH'

        ORDER BY date DESC
        LIMIT 10
    """).df().to_string(index=False))

    return len(missing)


# ==================================================
# 6. Save normalized Parquet with provenance
# ==================================================

def save_data(con, revision):

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_path = OUTPUT_PATH.with_suffix(".parquet.tmp")

    reader = con.execute("""
        SELECT
            CAST(date AS INTEGER) AS date,
            wind_code,
            CAST(free_float_shares AS DOUBLE)
                AS free_float_shares

        FROM free_float_candidate

        ORDER BY date, wind_code
    """).fetch_record_batch(100_000)

    schema = reader.schema.with_metadata({
        b"source": REPO_ID.encode(),
        b"source_revision": revision.encode(),
        b"source_field": b"free_share",
        b"source_unit": b"10000 shares",
        b"stored_unit": b"shares",
        b"downloaded_at_utc": (
            datetime.now(timezone.utc)
            .isoformat()
            .encode()
        ),
    })

    n_written = 0

    try:

        with pq.ParquetWriter(
            temp_path,
            schema,
            compression="zstd",
        ) as writer:

            for batch in reader:

                writer.write_batch(batch)
                n_written += batch.num_rows

        expected = con.execute("""
            SELECT COUNT(*)
            FROM free_float_candidate
        """).fetchone()[0]

        restored = pq.ParquetFile(temp_path)

        if restored.metadata.num_rows != expected:
            raise ValueError("Parquet row-count mismatch")

        if n_written != expected:
            raise ValueError("Incomplete Parquet write")

        if not restored.schema_arrow.equals(
            schema,
            check_metadata=True,
        ):
            raise ValueError("Parquet schema mismatch")

        temp_path.replace(OUTPUT_PATH)

    finally:

        if temp_path.exists():
            temp_path.unlink()

    print("\n=== DOWNLOAD COMPLETE ===")
    print("Saved:", OUTPUT_PATH)
    print("Rows :", n_written)
    print(
        "Size (MiB):",
        OUTPUT_PATH.stat().st_size / 1024**2,
    )


# ==================================================
# 7. Main acquisition pipeline
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description="Download historical free-float shares"
    )

    parser.add_argument(
        "--probe-only",
        action="store_true",
        help="Check source date without downloading CSV",
    )

    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow incomplete historical coverage",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing normalized Parquet",
    )

    args = parser.parse_args()

    if (
        OUTPUT_PATH.exists()
        and not args.overwrite
        and not args.probe_only
    ):

        print("Dataset already exists:", OUTPUT_PATH)
        return

    catalog = DataCatalog(ROOT)

    try:

        catalog.register()

        con = catalog.con

        register_equity_view(con)

        revision, source_end, required_end = (
            probe_source(con)
        )

        if args.probe_only:
            return

        if source_end < required_end and not args.allow_partial:

            raise ValueError(
                "Source history may be incomplete. "
                "Use --allow-partial only for exploratory work."
            )

        path = download_source(revision)

        prepare_data(con, path)

        n_missing = audit_data(con)

        if n_missing and not args.allow_partial:

            raise ValueError(
                f"{n_missing} sessions have no valid float data"
            )

        save_data(con, revision)

    finally:

        catalog.close()


if __name__ == "__main__":

    main()