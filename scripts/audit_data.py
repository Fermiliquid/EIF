
from pathlib import Path
from datetime import datetime
import re

from eif.catalog import DataCatalog


ROOT = Path(__file__).resolve().parents[1]

DATASETS = {
    "daily_primitives": "daily/primitives",
    "intraday_5min": "intraday/5min",
    "spread_distribution": "intraday/spread_distribution",
}


# ==================================================
# 1. Utility function
# ==================================================

def show(con, title, sql, params=None):

    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

    if params is None:
        params = []

    df = con.execute(sql, params).df()

    print(df.to_string(index=False))


# ==================================================
# 2. Dataset inventory
# ==================================================

def audit_inventory(root: Path) -> list[int]:

    print("\n" + "=" * 80)
    print("DATASET INVENTORY")
    print("=" * 80)

    date_sets = {}

    for name, relative_path in DATASETS.items():

        folder = root / "data" / relative_path

        files = sorted(folder.glob("*.parquet"))

        dates = set()
        invalid_names = []

        for file in files:

            match = re.fullmatch(
                r"date=(\d{8})\.parquet",
                file.name,
            )

            if match is None:
                invalid_names.append(file.name)
                continue

            date_string = match.group(1)

            try:
                datetime.strptime(date_string, "%Y%m%d")
                dates.add(int(date_string))
            except ValueError:
                invalid_names.append(file.name)

        date_sets[name] = dates

        size_bytes = sum(
            file.stat().st_size
            for file in files
        )

        print(f"\nDataset: {name}")
        print(f"Path: {folder}")
        print(f"Files: {len(files):,}")
        print(f"Trading dates: {len(dates):,}")
        print(f"Disk size: {size_bytes / 1024**3:.3f} GiB")
        print(f"First date: {min(dates) if dates else None}")
        print(f"Last date: {max(dates) if dates else None}")
        print(f"Invalid filenames: {invalid_names[:10]}")

    # Check whether all datasets cover the same dates.

    daily_dates = date_sets["daily_primitives"]

    for name, dates in date_sets.items():

        missing = sorted(daily_dates - dates)
        extra = sorted(dates - daily_dates)

        print(f"\nDate comparison: {name}")
        print(f"Missing relative to daily: {len(missing)}")
        print(f"Missing examples: {missing[:10]}")
        print(f"Extra relative to daily: {len(extra)}")

    common_dates = sorted(
        set.intersection(*date_sets.values())
    )

    print(f"\nCommon trading dates: {len(common_dates):,}")

    if not common_dates:
        raise ValueError("No common trading dates")

    # Select representative dates for intraday audits.

    sample_dates = sorted({
        common_dates[0],
        common_dates[len(common_dates) // 2],
        common_dates[-1],
    })

    print(f"Intraday audit dates: {sample_dates}")

    return sample_dates


# ==================================================
# 3. Schema inspection
# ==================================================

def audit_schema(con):

    for name in DATASETS:

        show(
            con,
            f"SCHEMA: {name}",
            f"DESCRIBE SELECT * FROM {name}",
        )


# ==================================================
# 4. Daily data quality
# ==================================================

def audit_daily(con):

    show(
        con,
        "DAILY DATA SUMMARY",
        """
        SELECT
            COUNT(*) AS total_rows,
            COUNT(DISTINCT date) AS trading_days,
            COUNT(DISTINCT wind_code) AS securities,
            MIN(date) AS first_date,
            MAX(date) AS last_date
        FROM audit_daily_base
        """,
    )

    show(
        con,
        "COVERAGE BY YEAR",
        """
        SELECT
            CAST(FLOOR(date / 10000) AS INTEGER)
                AS year,
            COUNT(*) AS total_rows,
            COUNT(DISTINCT date) AS trading_days,
            COUNT(DISTINCT wind_code) AS securities,
            COUNT(close) AS valid_close,
            COUNT(spread_mean) AS valid_spread,
            COUNT(depth5_mean) AS valid_depth
        FROM audit_daily_base
        GROUP BY year
        ORDER BY year
        """,
    )

    show(
        con,
        "DUPLICATE STOCK-DATE KEYS",
        """
        SELECT
            date,
            wind_code,
            COUNT(*) AS n_records
        FROM audit_daily_base
        GROUP BY date, wind_code
        HAVING COUNT(*) > 1
        LIMIT 20
        """,
    )

    # Dynamically calculate missing-value coverage
    # for every column.

    columns = [
        row[0]
        for row in con.execute(
            "DESCRIBE audit_daily_base"
        ).fetchall()
    ]

    expressions = []

    for column in columns:

        expressions.append(
            f"""
            ROUND(
                100.0 * COUNT("{column}") / COUNT(*),
                4
            ) AS "{column}"
            """
        )

    coverage_sql = (
        "SELECT "
        + ", ".join(expressions)
        + " FROM audit_daily_base"
    )

    coverage = con.execute(coverage_sql).df()

    print("\nCOLUMN NON-NULL COVERAGE (%)")
    print(coverage.T.to_string(header=False))

    show(
        con,
        "OHLCV VALIDITY",
        """
        SELECT
            COUNT(*) AS total_rows,

            COUNT(*) FILTER (
                WHERE open IS NULL
                   OR high IS NULL
                   OR low IS NULL
                   OR close IS NULL
            ) AS missing_ohlc,

            COUNT(*) FILTER (
                WHERE open <= 0
                   OR high <= 0
                   OR low <= 0
                   OR close <= 0
                   OR NOT ISFINITE(open)
                   OR NOT ISFINITE(high)
                   OR NOT ISFINITE(low)
                   OR NOT ISFINITE(close)
            ) AS invalid_prices,

            COUNT(*) FILTER (
                WHERE high < low
                   OR open > high
                   OR open < low
                   OR close > high
                   OR close < low
            ) AS inconsistent_ohlc,

            COUNT(*) FILTER (
                WHERE prev_close <= 0
                   OR NOT ISFINITE(prev_close)
            ) AS invalid_prev_close,

            COUNT(*) FILTER (
                WHERE volume < 0
                   OR NOT ISFINITE(volume)
            ) AS invalid_volume,

            COUNT(*) FILTER (
                WHERE notional < 0
                   OR NOT ISFINITE(notional)
            ) AS invalid_notional,

            COUNT(*) FILTER (
                WHERE volume = 0
            ) AS zero_volume,

            COUNT(*) FILTER (
                WHERE volume > 0
                  AND notional = 0
            ) AS positive_volume_zero_notional,

            COUNT(*) FILTER (
                WHERE close30_notional < 0
                   OR close30_notional > notional
            ) AS invalid_close30_notional

        FROM audit_daily_base
        """,
    )

    show(
        con,
        "DAILY QUANTITY DISTRIBUTIONS",
        """
        SELECT
            MEDIAN(close) AS median_close,
            MEDIAN(volume) AS median_volume,
            MEDIAN(notional) AS median_notional,
            MEDIAN(depth5_mean) AS median_depth5,

            MEDIAN(
                spread_coverage_seconds
            ) AS median_spread_seconds,

            MEDIAN(
                valid_return_intervals
            ) AS median_return_intervals

        FROM audit_daily_base
        """,
    )


# ==================================================
# 5. Infer the relative volume/notional scale
# ==================================================

def audit_units(con):

    con.execute("""
        CREATE OR REPLACE TEMP VIEW audit_vwap AS

        SELECT
            date,
            wind_code,
            CAST(FLOOR(date / 10000) AS INTEGER)
                AS year,
            RIGHT(wind_code, 2) AS exchange,
            open,
            high,
            low,
            close,
            volume,
            notional,

            notional / volume AS raw_vwap,

            close / (notional / volume)
                AS implied_scale

        FROM audit_daily_base

        WHERE volume > 0
          AND notional > 0
          AND low > 0
          AND high >= low
          AND close BETWEEN low AND high
          AND ISFINITE(volume)
          AND ISFINITE(notional)
          AND ISFINITE(low)
          AND ISFINITE(high)
          AND ISFINITE(close)
    """)

    show(
        con,
        "IMPLIED VWAP SCALE BY YEAR AND EXCHANGE",
        """
        SELECT
            year,
            exchange,
            COUNT(*) AS observations,

            QUANTILE_CONT(implied_scale, 0.10)
                AS scale_p10,

            MEDIAN(implied_scale)
                AS scale_median,

            QUANTILE_CONT(implied_scale, 0.90)
                AS scale_p90

        FROM audit_vwap
        GROUP BY year, exchange
        ORDER BY year, exchange
        """,
    )

    show(
        con,
        "VWAP UNIT CONVERSION CANDIDATES",
        """
        WITH candidates(factor) AS (

            VALUES
                (0.0001),
                (0.001),
                (0.01),
                (0.1),
                (1.0),
                (10.0),
                (100.0),
                (1000.0),
                (10000.0)

        )

        SELECT
            factor AS notional_scale_over_volume_scale,

            COUNT(*) AS tested_rows,

            ROUND(
                100.0 * AVG(
                    CASE
                        WHEN raw_vwap * factor
                             BETWEEN low AND high
                        THEN 1.0
                        ELSE 0.0
                    END
                ),
                4
            ) AS within_ohlc_pct,

            ROUND(
                100.0 * AVG(
                    CASE
                        WHEN raw_vwap * factor
                             BETWEEN low - 0.01
                                 AND high + 0.01
                        THEN 1.0
                        ELSE 0.0
                    END
                ),
                4
            ) AS within_ohlc_tolerance_pct

        FROM audit_vwap
        CROSS JOIN candidates

        GROUP BY factor
        ORDER BY within_ohlc_pct DESC
        """,
    )

    show(
        con,
        "EXAMPLE VWAP OBSERVATIONS",
        """
        SELECT
            date,
            wind_code,
            low,
            high,
            close,
            volume,
            notional,
            raw_vwap,
            implied_scale

        FROM audit_vwap

        WHERE wind_code IN (
            '000001.SZ',
            '600000.SH',
            '600519.SH'
        )

        ORDER BY date DESC, wind_code
        LIMIT 20
        """,
    )


# ==================================================
# 6. Examine previous-close convention
# ==================================================

def audit_prev_close(con):

    con.execute("""
        CREATE OR REPLACE TEMP VIEW
            audit_price_reference AS

        WITH calendar AS (

            SELECT
                date,

                ROW_NUMBER() OVER (
                    ORDER BY date
                ) AS session_idx

            FROM (
                SELECT DISTINCT date
                FROM audit_daily_base
            )

        ),

        base AS (

            SELECT
                p.date,
                p.wind_code,
                c.session_idx,
                p.close,
                p.prev_close

            FROM audit_daily_base AS p

            JOIN calendar AS c
                USING (date)

        ),

        history AS (

            SELECT
                *,

                LAG(close) OVER w
                    AS previous_actual_close,

                LAG(session_idx) OVER w
                    AS previous_session_idx

            FROM base

            WINDOW w AS (
                PARTITION BY wind_code
                ORDER BY session_idx
            )

        )

        SELECT
            *,

            prev_close / previous_actual_close - 1
                AS reference_difference,

            close / previous_actual_close - 1
                AS raw_return,

            close / prev_close - 1
                AS reference_return

        FROM history

        WHERE previous_session_idx = session_idx - 1
          AND previous_actual_close > 0
          AND prev_close > 0
          AND close > 0
          AND ISFINITE(previous_actual_close)
          AND ISFINITE(prev_close)
          AND ISFINITE(close)
    """)

    show(
        con,
        "PREVIOUS-CLOSE AGREEMENT",
        """
        SELECT
            COUNT(*) AS comparable_rows,

            COUNT(*) FILTER (
                WHERE ABS(
                    prev_close - previous_actual_close
                ) > 0.005
            ) AS difference_over_half_cent,

            COUNT(*) FILTER (
                WHERE ABS(reference_difference) > 0.01
            ) AS difference_over_1pct,

            COUNT(*) FILTER (
                WHERE ABS(reference_difference) > 0.10
            ) AS difference_over_10pct,

            MEDIAN(
                ABS(reference_difference)
            ) AS median_abs_difference

        FROM audit_price_reference
        """,
    )

    show(
        con,
        "LARGEST PREVIOUS-CLOSE DISCREPANCIES",
        """
        SELECT
            date,
            wind_code,
            previous_actual_close,
            prev_close,
            close,

            ROUND(
                reference_difference * 100, 4
            ) AS reference_difference_pct,

            ROUND(
                raw_return * 100, 4
            ) AS raw_return_pct,

            ROUND(
                reference_return * 100, 4
            ) AS reference_return_pct

        FROM audit_price_reference

        WHERE ABS(reference_difference) > 0.01

        ORDER BY ABS(reference_difference) DESC

        LIMIT 30
        """,
    )


# ==================================================
# 7. Intraday state validation
# ==================================================

def audit_intraday(con, sample_dates):

    show(
        con,
        "5-MINUTE DATA SUMMARY",
        """
        SELECT
            date,
            COUNT(*) AS n_rows,
            COUNT(DISTINCT wind_code) AS securities,

            COUNT(*) FILTER (
                WHERE bar_id = 0
            ) AS opening_anchors,

            COUNT(*) FILTER (
                WHERE mid IS NULL
            ) AS missing_mid,

            COUNT(*) FILTER (
                WHERE depth5 IS NULL
            ) AS missing_depth,

            COUNT(*) FILTER (
                WHERE mid IS NOT NULL
                  AND mid_age_seconds > 30
            ) AS stale_valid_mid,

            COUNT(*) FILTER (
                WHERE depth5 IS NOT NULL
                  AND depth_age_seconds > 30
            ) AS stale_valid_depth,

            COUNT(*) FILTER (
                WHERE session_id NOT IN (1, 2)
                   OR bar_id NOT BETWEEN 0 AND 24
            ) AS invalid_bar,

            COUNT(*) FILTER (
                WHERE imbalance5 NOT BETWEEN -1 AND 1
            ) AS invalid_imbalance,

            COUNT(*) FILTER (
                WHERE volume_5m < 0
                   OR notional_5m < 0
            ) AS negative_activity

        FROM audit_5min

        GROUP BY date
        ORDER BY date
        """,
    )

    show(
        con,
        "5-MINUTE DUPLICATE KEYS",
        """
        SELECT
            date,
            wind_code,
            session_id,
            bar_id,
            COUNT(*) AS n_records

        FROM audit_5min

        GROUP BY
            date,
            wind_code,
            session_id,
            bar_id

        HAVING COUNT(*) > 1
        LIMIT 20
        """,
    )

    show(
        con,
        "NUMBER OF INTRADAY STATES PER STOCK",
        """
        WITH counts AS (

            SELECT
                date,
                wind_code,
                COUNT(*) AS n_states

            FROM audit_5min
            GROUP BY date, wind_code

        )

        SELECT
            date,
            MIN(n_states) AS min_states,
            MEDIAN(n_states) AS median_states,
            MAX(n_states) AS max_states

        FROM counts
        GROUP BY date
        ORDER BY date
        """,
    )


# ==================================================
# 8. Spread-distribution consistency
# ==================================================

def audit_spread(con, sample_dates):

    show(
        con,
        "SPREAD DISTRIBUTION SUMMARY",
        """
        SELECT
            date,
            COUNT(*) AS n_rows,
            COUNT(DISTINCT wind_code) AS securities,
            MIN(spread) AS min_spread,
            MEDIAN(spread) AS median_distinct_spread,
            MAX(spread) AS max_spread,

            COUNT(*) FILTER (
                WHERE spread <= 0
                   OR NOT ISFINITE(spread)
                   OR observed_seconds <= 0
                   OR NOT ISFINITE(observed_seconds)
                   OR spread IS NULL
                   OR observed_seconds IS NULL
            ) AS invalid_records

        FROM audit_spread_hist

        GROUP BY date
        ORDER BY date
        """,
    )

    show(
        con,
        "RECONSTRUCTED SPREAD STATISTICS",
        """
        WITH distribution AS (

            SELECT
                *,

                SUM(observed_seconds) OVER (

                    PARTITION BY date, wind_code
                    ORDER BY spread

                    ROWS BETWEEN
                        UNBOUNDED PRECEDING
                        AND CURRENT ROW

                ) AS cumulative_seconds,

                SUM(observed_seconds) OVER (
                    PARTITION BY date, wind_code
                ) AS total_seconds

            FROM audit_spread_hist

            WHERE spread > 0
              AND observed_seconds > 0
              AND ISFINITE(spread)
              AND ISFINITE(observed_seconds)

        ),

        reconstructed AS (

            SELECT
                date,
                wind_code,

                SUM(spread * observed_seconds)
                    / SUM(observed_seconds)
                    AS reconstructed_mean,

                MIN(spread) FILTER (
                    WHERE cumulative_seconds
                        >= 0.9 * total_seconds
                ) AS reconstructed_p90,

                SUM(observed_seconds)
                    AS reconstructed_seconds

            FROM distribution

            GROUP BY date, wind_code

        )

        SELECT
            r.date,
            COUNT(*) AS matched_stocks,

            MAX(ABS(
                r.reconstructed_mean - d.spread_mean
            )) AS max_mean_error,

            MAX(ABS(
                r.reconstructed_p90 - d.spread_p90
            )) AS max_p90_error,

            MAX(ABS(
                r.reconstructed_seconds
                - d.spread_coverage_seconds
            )) AS max_coverage_error,

            COUNT(*) FILTER (
                WHERE r.reconstructed_seconds > 14220.01
            ) AS excessive_coverage

        FROM reconstructed AS r

        INNER JOIN audit_daily_base AS d
            USING (date, wind_code)

        GROUP BY r.date
        ORDER BY r.date
        """,
    )

    print("""
    ======= check the abnormal identifiers =======
    """)
    df = con.execute("""
        WITH security_history AS (

            SELECT
                wind_code,
                COUNT(DISTINCT date) AS n_days

            FROM daily_primitives

            WHERE date BETWEEN 20240101 AND 20241231

            GROUP BY wind_code

        )

        SELECT
            CASE
                WHEN n_days = 1 THEN '01. Single day'
                WHEN n_days <= 5 THEN '02. 2-5 days'
                WHEN n_days <= 20 THEN '03. 6-20 days'
                WHEN n_days <= 60 THEN '04. 21-60 days'
                WHEN n_days <= 120 THEN '05. 61-120 days'
                ELSE '06. More than 120 days'
            END AS history_length,

            COUNT(*) AS n_securities

        FROM security_history

        GROUP BY history_length
        ORDER BY history_length
    """).df()

    print(df.to_string(index=False))

    print("""
    ======= check the abnormal identifiers =======
    """)


    df = con.execute("""
        SELECT
            wind_code,
            ANY_VALUE(ex_code) AS ex_code,
            MIN(date) AS first_date,
            COUNT(*) AS n_days,
            ANY_VALUE(close) AS close,
            ANY_VALUE(volume) AS volume,
            ANY_VALUE(notional) AS notional

        FROM daily_primitives

        WHERE date BETWEEN 20240101 AND 20241231

        GROUP BY wind_code

        HAVING COUNT(*) = 1

        ORDER BY first_date, wind_code

        LIMIT 100
    """).df()

    print(df.to_string(index=False))


    df = con.execute("""
        WITH security_history AS (

            SELECT
                wind_code,
                COUNT(*) AS n_days

            FROM daily_primitives

            WHERE date BETWEEN 20240101 AND 20241231

            GROUP BY wind_code

        )

        SELECT
            RIGHT(wind_code, 2) AS exchange,
            LEFT(wind_code, 3) AS prefix,

            COUNT(*) AS n_securities,

            COUNT(*) FILTER (
                WHERE n_days <= 5
            ) AS short_lived,

            COUNT(*) FILTER (
                WHERE n_days > 120
            ) AS long_lived

        FROM security_history

        GROUP BY exchange, prefix

        ORDER BY short_lived DESC

        LIMIT 50
    """).df()

    print(df.to_string(index=False))


    df = con.execute("""
        WITH short_lived AS (

            SELECT wind_code

            FROM daily_primitives

            WHERE date BETWEEN 20240101 AND 20241231

            GROUP BY wind_code

            HAVING COUNT(*) <= 5

        )

        SELECT
            d.date,

            COUNT(*) AS total_securities,

            COUNT(s.wind_code) AS short_lived_securities,

            ROUND(
                100.0 * COUNT(s.wind_code) / COUNT(*),
                2
            ) AS short_lived_pct

        FROM daily_primitives AS d

        LEFT JOIN short_lived AS s
            USING (wind_code)

        WHERE d.date BETWEEN 20240101 AND 20241231

        GROUP BY d.date

        ORDER BY short_lived_securities DESC

        LIMIT 30
    """).df()

    print(df.to_string(index=False))


# ==================================================
# 9. Main function
# ==================================================

def main():

    # Inspect physical files before querying their data.

    sample_dates = audit_inventory(ROOT)

    catalog = DataCatalog(ROOT)

    try:

        catalog.register()

        con = catalog.con

        # Inspect the existing dataset schemas.

        audit_schema(con)

        # Materialize the daily primitives once into
        # a temporary DuckDB table.
        #
        # This avoids repeatedly scanning thousands
        # of Parquet files during the audit.

        print("\nPreparing temporary daily audit table...")

        con.execute("""
            CREATE OR REPLACE TEMP TABLE audit_daily_base AS
            SELECT *
            FROM daily_primitives
        """)

        audit_daily(con)
        audit_units(con)
        audit_prev_close(con)

        # Read only selected dates from the much
        # larger intraday datasets.

        for view_name, folder in (
            ("audit_5min", "intraday/5min"),
            ("audit_spread_hist", "intraday/spread_distribution"),
        ):

            paths = [
                str(
                    ROOT / "data" / folder
                    / f"date={date}.parquet"
                )
                for date in sample_dates
            ]

            con.read_parquet(
                paths,
                hive_partitioning=False,
            ).create_view(
                view_name,
                replace=True,
            )

        audit_intraday(con, sample_dates)
        audit_spread(con, sample_dates)

        print("\n" + "=" * 80)
        print("DATA AUDIT COMPLETED")
        print("=" * 80)

        print(
            "Review the results before confirming "
            "data units or corporate-action conventions."
        )



    finally:

        catalog.close()


if __name__ == "__main__":
    main()
