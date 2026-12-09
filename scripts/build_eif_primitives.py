"""One remote read per trading date: daily primitives, 5-minute states, spread distribution.
"""

from pathlib import Path
import re, time
import duckdb
from duckdb import DuckDBPyConnection
from huggingface_hub import HfApi
from tqdm import tqdm

REPO = "venvoo/china-a-share-l2-level2-limit-order-book-tick-data"
DATE_START = 20170101
DATE_END = 20270101  # exclusive
ROOT = Path("data")
DAILY = ROOT / "daily" / "primitives"
FIVE_MIN = ROOT / "intraday" / "5min"
SPREAD_HIST = ROOT / "intraday" / "spread_distribution"
for directory in (DAILY, FIVE_MIN, SPREAD_HIST):
    directory.mkdir(parents=True, exist_ok=True)


def trading_dates(api: HfApi, revision: str) -> list[int]:
    paths = api.list_repo_files(REPO, repo_type="dataset", revision=revision)
    return sorted({
        int(p.split("/")[0])
        for p in paths
        if p.endswith("/行情.parquet")
        and p.split("/")[0].isdigit()
        and DATE_START <= int(p.split("/")[0]) < DATE_END
    })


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
    con.execute("SET memory_limit = '24GB'")  # adjust to available memory
    con.execute("SET temp_directory = 'data/duckdb_tmp'")
    return con


def parquet_write(con: DuckDBPyConnection, table: str, path: Path) -> None:
    # Paths are constructed locally from the fixed output directories and integer date.
    con.execute(f"COPY (SELECT * FROM {table}) TO '{path.as_posix()}' "
                "(FORMAT PARQUET, COMPRESSION ZSTD)")


def extract_day(date: int, revision: str, con: DuckDBPyConnection) -> None:
    daily_path = DAILY / f"date={date}.parquet"
    five_path = FIVE_MIN / f"date={date}.parquet"
    spread_path = SPREAD_HIST / f"date={date}.parquet"
    paths = (daily_path, five_path, spread_path)
    if all(p.exists() for p in paths):
        return
    # An interrupted date may have written only one or two outputs.
    for path in paths:
        if path.exists():
            path.unlink()

    url = f"hf://datasets/{REPO}@{revision}/{date}/行情.parquet"

    # ONE remote Parquet read; all subsequent queries use local DuckDB temp tables.
    raw_columns = [
        "date", "UPPER(wind_code) AS wind_code", "ex_code", "time",
        "price", "open", "high", "low", "prev_close",
        "cum_volume", "cum_amount",
    ]
    for level in range(1, 6):
        raw_columns.extend([
            f"bid_px{level}", f"ask_px{level}",
            f"bid_vol{level}", f"ask_vol{level}",
        ])


    # Remote Parquet read with automatic retries.
    sql = (
        "CREATE OR REPLACE TEMP TABLE raw AS SELECT "
        + ", ".join(raw_columns)
        + " FROM read_parquet(?) WHERE wind_code IS NOT NULL AND time IS NOT NULL"
    )

    max_retries = 10

    for attempt in range(1, max_retries + 1):
        try:
            con.execute(sql, [url])
            break

        except (duckdb.HTTPException, duckdb.SerializationException) as e:
            error = str(e)

            if "HTTP 429" in error:
                # Read Hugging Face's Retry-After header if available.
                match = re.search(r'header_Retry-After"\s*:\s*"(\d+)"', error)
                wait = int(match.group(1)) + 5 if match else 300

                tqdm.write(
                    f"[{date}] Hugging Face rate limit hit (429). "
                    f"Waiting {wait}s. Retry {attempt}/{max_retries}"
                )

            elif "HTTP 499" in error:
                wait = 60
                tqdm.write(
                    f"[{date}] HTTP 499 encountered. "
                    f"Waiting {wait}s. Retry {attempt}/{max_retries}"
                )

            else:
                raise

            if attempt == max_retries:
                raise RuntimeError(
                    f"Failed to download {date} after {max_retries} attempts"
                ) from e

            time.sleep(wait)

    '''
    con.execute(
        "CREATE OR REPLACE TEMP TABLE raw AS SELECT "
        + ", ".join(raw_columns)
        + " FROM read_parquet(?) WHERE wind_code IS NOT NULL AND time IS NOT NULL",
        [url],
    )'''

    # OHLCV and end-of-day counters, including the closing auction.
    con.execute("""
        CREATE OR REPLACE TEMP TABLE daily_base AS
        SELECT
            date, wind_code, ANY_VALUE(ex_code) AS ex_code,
            ARG_MIN(CASE WHEN open > 0 AND open < 100000000
                         THEN open END, time) / 10000.0 AS open,
            MAX(CASE WHEN high > 0 AND high < 100000000
                     THEN high END) / 10000.0 AS high,
            MIN(CASE WHEN low > 0 AND low < 100000000
                     THEN low END) / 10000.0 AS low,
            ARG_MAX(CASE WHEN price > 0 AND price < 100000000
                         THEN price END, time) / 10000.0 AS close,
            ANY_VALUE(CASE WHEN prev_close > 0 AND prev_close < 100000000
                           THEN prev_close END) / 10000.0 AS prev_close,
            ARG_MAX(cum_volume, time) AS volume,
            ARG_MAX(cum_amount, time) AS notional,
            ARG_MAX(cum_amount, time) FILTER (WHERE time <= 150100000)
            - ARG_MAX(cum_amount, time) FILTER (WHERE time <= 143000000)
                AS close30_notional,
            COUNT(*) AS snapshot_count,
            MIN(time) AS first_time,
            MAX(time) AS last_time
        FROM raw
        GROUP BY date, wind_code
    """)

    bid_qty = " + ".join(f"bid_vol{i}" for i in range(1, 6))
    ask_qty = " + ".join(f"ask_vol{i}" for i in range(1, 6))
    depth_expr = " + ".join(
        f"(bid_px{i} * bid_vol{i} + ask_px{i} * ask_vol{i}) / 10000.0"
        for i in range(1, 6)
    )
    bid_dist = " + ".join(
        f"bid_vol{i} * (mid - bid_px{i} / 10000.0) / mid"
        for i in range(1, 6)
    )
    ask_dist = " + ".join(
        f"ask_vol{i} * (ask_px{i} / 10000.0 - mid) / mid"
        for i in range(1, 6)
    )
    valid_levels = " AND ".join(
        f"bid_px{i} > 0 AND ask_px{i} > 0 "
        f"AND bid_px{i} < 100000000 AND ask_px{i} < 100000000 "
        f"AND bid_vol{i} > 0 AND ask_vol{i} > 0"
        for i in range(1, 6)
    )
    ordered_levels = " AND ".join(
        [f"bid_px{i} >= bid_px{i+1} AND ask_px{i} <= ask_px{i+1}" for i in range(1, 5)]
    )
    # HHMMSSmmm -> seconds from midnight (e.g. 103807810 => 10:38:07.810).
    seconds_expr = """(
        FLOOR(time / 10000000) * 3600
        + (FLOOR(time / 100000) % 100) * 60
        + (FLOOR(time / 1000) % 100)
        + (time % 1000) / 1000.0
    )"""
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE book AS
        WITH base AS (
            SELECT *,
                {seconds_expr} AS tsec,
                CASE
                    WHEN time BETWEEN 93000000 AND 113000000 THEN 1
                    WHEN time BETWEEN 130000000 AND 150000000 THEN 2
                END AS session_id,
                ({bid_qty}) AS bid_qty5,
                ({ask_qty}) AS ask_qty5,
                bid_px1 > 0 AND ask_px1 > bid_px1
                    AND ask_px1 < 100000000 AS valid_l1,
                bid_px1 > 0 AND ask_px1 > bid_px1
                    AND ask_px1 < 100000000 AND ({valid_levels}) AND ({ordered_levels}) AS valid_l5
            FROM raw
        ),
        metrics AS (
            SELECT *,
                CASE WHEN valid_l1 THEN (bid_px1 + ask_px1) / 20000.0 END AS mid,
                CASE WHEN valid_l1 THEN
                    2.0 * (ask_px1 - bid_px1) / (ask_px1 + bid_px1)
                END AS spread,
                CASE WHEN valid_l1 AND bid_vol1 + ask_vol1 > 0 THEN
                    (bid_vol1 - ask_vol1) / (bid_vol1 + ask_vol1)
                END AS imbalance1,
                CASE WHEN valid_l5 THEN ({depth_expr}) END AS depth5,
                CASE WHEN valid_l5 AND bid_qty5 + ask_qty5 > 0 THEN
                    (bid_qty5 - ask_qty5) / (bid_qty5 + ask_qty5)
                END AS imbalance5,
                CASE WHEN valid_l5 AND bid_qty5 + ask_qty5 > 0 THEN
                    (bid_vol1 + ask_vol1) / (bid_qty5 + ask_qty5)
                END AS top_concentration
            FROM base
            WHERE session_id IS NOT NULL
        ),
        slope AS (
            SELECT *,
                CASE WHEN valid_l5 THEN ({bid_dist}) END AS bid_distance,
                CASE WHEN valid_l5 THEN ({ask_dist}) END AS ask_distance
            FROM metrics
        )
        SELECT
            date, wind_code, time, tsec, session_id,
            LEAST(24, GREATEST(1, CEIL(
                (tsec - CASE WHEN session_id = 1 THEN 34200 ELSE 46800 END)
                / 300.0
            )::INTEGER)) AS bar_id,
            cum_volume, cum_amount, mid, spread, depth5,
            imbalance1, imbalance5, top_concentration,
            CASE WHEN valid_l5 AND bid_distance > 0 AND ask_distance > 0 THEN
                (bid_qty5 / bid_distance - ask_qty5 / ask_distance)
                / (bid_qty5 / bid_distance + ask_qty5 / ask_distance)
            END AS slope_asymmetry,
            CASE WHEN imbalance1 IS NOT NULL AND spread IS NOT NULL
                THEN spread * imbalance1 / 2.0 END AS microprice_deviation
        FROM slope
    """)
    con.execute("DROP TABLE raw")

    # Quote durations: use the next snapshot, capped at 15 seconds.
    # The afternoon 14:57-15:00 auction is retained for closing diagnostics,
    # but excluded from continuous-session averages and spread distributions.
    con.execute("""
        CREATE OR REPLACE TEMP TABLE book_weighted AS
        WITH sequenced AS (
            SELECT *,
                LEAD(tsec) OVER (
                    PARTITION BY wind_code, session_id ORDER BY tsec, time
                ) AS next_tsec
            FROM book
        ), duration AS (
            SELECT *,
                LEAST(15.0, GREATEST(0.0,
                    LEAST(COALESCE(next_tsec,
                        CASE WHEN session_id = 1 THEN 41400 ELSE 54000 END),
                        CASE WHEN session_id = 1 THEN 41400 ELSE 54000 END)
                    - tsec
                )) AS quote_seconds
            FROM sequenced
        )
        SELECT *,
            CASE WHEN session_id = 1 THEN quote_seconds
                 WHEN tsec < 53820 THEN LEAST(quote_seconds, 53820 - tsec)
                 ELSE 0.0
            END AS continuous_seconds
        FROM duration
    """)

    # Weighted distribution is essential for reconstructing F37 (20-day threshold).
    con.execute("""
        CREATE OR REPLACE TEMP TABLE spread_hist AS
        SELECT date, wind_code, spread,
               SUM(continuous_seconds) AS observed_seconds
        FROM book_weighted
        WHERE spread IS NOT NULL AND continuous_seconds > 0
        GROUP BY date, wind_code, spread
    """)
    parquet_write(con, "spread_hist", spread_path)

    # Weighted nearest-rank p90; exact for the retained duration-weighted states.
    con.execute("""
        CREATE OR REPLACE TEMP TABLE spread_p90 AS
        WITH dist AS (
            SELECT *,
                SUM(observed_seconds) OVER (
                    PARTITION BY date, wind_code ORDER BY spread
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS cumulative_seconds,
                SUM(observed_seconds) OVER (
                    PARTITION BY date, wind_code
                ) AS total_seconds
            FROM spread_hist
        )
        SELECT date, wind_code,
            MIN(spread) FILTER (
                WHERE cumulative_seconds >= 0.90 * total_seconds
            ) AS spread_p90
        FROM dist
        GROUP BY date, wind_code
    """)

    con.execute("""
        CREATE OR REPLACE TEMP TABLE daily_book AS
        SELECT date, wind_code,
            SUM(spread * continuous_seconds)
            / NULLIF(SUM(continuous_seconds) FILTER (
                WHERE spread IS NOT NULL), 0) AS spread_mean,
            SUM(depth5 * continuous_seconds)
            / NULLIF(SUM(continuous_seconds) FILTER (
                WHERE depth5 IS NOT NULL), 0) AS depth5_mean,
            SUM(depth5 * depth5 * continuous_seconds)
            / NULLIF(SUM(continuous_seconds) FILTER (
                WHERE depth5 IS NOT NULL), 0) AS depth5_mean_sq,
            SUM(imbalance1 * continuous_seconds)
            / NULLIF(SUM(continuous_seconds) FILTER (
                WHERE imbalance1 IS NOT NULL), 0) AS imbalance1_mean,
            SUM(imbalance5 * continuous_seconds)
            / NULLIF(SUM(continuous_seconds) FILTER (
                WHERE imbalance5 IS NOT NULL), 0) AS imbalance5_mean,
            SUM(top_concentration * continuous_seconds)
            / NULLIF(SUM(continuous_seconds) FILTER (
                WHERE top_concentration IS NOT NULL), 0) AS top_concentration_mean,
            SUM(slope_asymmetry * continuous_seconds)
            / NULLIF(SUM(continuous_seconds) FILTER (
                WHERE slope_asymmetry IS NOT NULL), 0) AS slope_asymmetry_mean,
            SUM(microprice_deviation * continuous_seconds)
            / NULLIF(SUM(continuous_seconds) FILTER (
                WHERE microprice_deviation IS NOT NULL), 0) AS microprice_deviation_mean,
            SUM(CASE WHEN imbalance5 > 0 AND tsec >= 52200
                     THEN quote_seconds ELSE 0 END)
            / NULLIF(SUM(CASE WHEN imbalance5 IS NOT NULL AND tsec >= 52200
                              THEN quote_seconds ELSE 0 END), 0)
                AS close30_positive_imbalance,
            SUM(continuous_seconds) FILTER (WHERE spread IS NOT NULL)
                AS spread_coverage_seconds,
            SUM(continuous_seconds) FILTER (WHERE depth5 IS NOT NULL)
                AS depth_coverage_seconds
        FROM book_weighted
        GROUP BY date, wind_code
    """)
    con.execute("DROP TABLE book_weighted")

    # Retain two session-opening anchors (bar_id=0). This allows the first
    # 5-minute return of both morning and afternoon to be reconstructed.
    # Regular intervals are bar_id=1..24, so there are up to 50 states/day.
    # Last valid observation in each 5-minute interval, with a 30-second freshness rule.
    con.execute("""
        CREATE OR REPLACE TEMP TABLE five_base AS
        WITH binned AS (
            SELECT date, wind_code, session_id, bar_id,
                CASE WHEN session_id = 1 THEN 34200 ELSE 46800 END
                    + 300 * bar_id AS bar_end_sec,
                ARG_MAX(mid, tsec) AS mid_raw,
                ARG_MAX(spread, tsec) AS spread_raw,
                ARG_MAX(depth5, tsec) AS depth_raw,
                ARG_MAX(imbalance1, tsec) AS imbalance1_raw,
                ARG_MAX(imbalance5, tsec) AS imbalance5_raw,
                MAX(tsec) FILTER (WHERE mid IS NOT NULL) AS last_mid_sec,
                MAX(tsec) FILTER (WHERE depth5 IS NOT NULL) AS last_depth_sec,
                ARG_MAX(cum_volume, tsec) AS cum_volume,
                ARG_MAX(cum_amount, tsec) AS cum_amount,
                COUNT(*) AS snapshots_in_bar
            FROM book
            GROUP BY date, wind_code, session_id, bar_id
        ), opening AS (
            SELECT date, wind_code, session_id, 0 AS bar_id,
                CASE WHEN session_id = 1 THEN 34200 ELSE 46800 END
                    AS bar_end_sec,
                ARG_MIN(mid, tsec) AS mid_raw,
                ARG_MIN(spread, tsec) AS spread_raw,
                ARG_MIN(depth5, tsec) AS depth_raw,
                ARG_MIN(imbalance1, tsec) AS imbalance1_raw,
                ARG_MIN(imbalance5, tsec) AS imbalance5_raw,
                MIN(tsec) FILTER (WHERE mid IS NOT NULL) AS last_mid_sec,
                MIN(tsec) FILTER (WHERE depth5 IS NOT NULL) AS last_depth_sec,
                ARG_MIN(cum_volume, tsec) AS cum_volume,
                ARG_MIN(cum_amount, tsec) AS cum_amount,
                COUNT(*) AS snapshots_in_bar
            FROM book
            WHERE tsec < CASE WHEN session_id = 1 THEN 34230 ELSE 46830 END
            GROUP BY date, wind_code, session_id
        ), all_bars AS (
            SELECT * FROM binned
            UNION ALL
            SELECT * FROM opening
        ), sampled AS (
            SELECT *,
                CASE WHEN bar_end_sec - last_mid_sec <= 30
                     THEN mid_raw END AS mid,
                CASE WHEN bar_end_sec - last_mid_sec <= 30
                     THEN spread_raw END AS spread,
                CASE WHEN bar_end_sec - last_mid_sec <= 30
                     THEN imbalance1_raw END AS imbalance1,
                CASE WHEN bar_end_sec - last_depth_sec <= 30
                     THEN depth_raw END AS depth5,
                CASE WHEN bar_end_sec - last_depth_sec <= 30
                     THEN imbalance5_raw END AS imbalance5
            FROM all_bars
        ), lagged AS (
            SELECT *,
                LAG(cum_volume) OVER (
                    PARTITION BY date, wind_code ORDER BY session_id, bar_id
                ) AS previous_cum_volume,
                LAG(cum_amount) OVER (
                    PARTITION BY date, wind_code ORDER BY session_id, bar_id
                ) AS previous_cum_amount
            FROM sampled
        )
        SELECT date, wind_code, session_id, bar_id, bar_end_sec,
            mid, spread, depth5, imbalance1, imbalance5,
            CASE WHEN cum_volume >= previous_cum_volume
                 THEN cum_volume - previous_cum_volume END AS volume_5m,
            CASE WHEN cum_amount >= previous_cum_amount
                 THEN cum_amount - previous_cum_amount END AS notional_5m,
            snapshots_in_bar,
            ABS(bar_end_sec - last_mid_sec) AS mid_age_seconds,
            ABS(bar_end_sec - last_depth_sec) AS depth_age_seconds
        FROM lagged
    """)
    parquet_write(con, "five_base", five_path)
    con.execute("DROP TABLE book")

    # Same-session consecutive pairs; afternoon final 5m bin includes auction
    # and is intentionally excluded from realized-variance / persistence sums.
    con.execute("""
        CREATE OR REPLACE TEMP TABLE daily_five AS
        WITH shifted AS (
            SELECT *,
                LAG(bar_id) OVER w AS previous_bar,
                LAG(mid) OVER w AS previous_mid,
                LAG(imbalance5) OVER w AS previous_imbalance5,
                LAG(depth5) OVER w AS previous_depth5,
                LEAD(bar_id) OVER w AS next_bar,
                LEAD(depth5) OVER w AS next_depth5
            FROM five_base
            WINDOW w AS (PARTITION BY date, wind_code, session_id ORDER BY bar_id)
        ), paired AS (
            SELECT *,
                CASE WHEN previous_bar = bar_id - 1
                       AND mid > 0 AND previous_mid > 0
                       AND (session_id = 1 OR bar_id < 24)
                     THEN LN(mid / previous_mid)
                END AS ret_5m,
                CASE WHEN previous_bar = bar_id - 1
                       AND previous_depth5 > 0 AND depth5 > 0
                       AND next_bar = bar_id + 1 AND next_depth5 > 0
                       AND (session_id = 1 OR next_bar < 24)
                       AND (previous_depth5 - depth5) / previous_depth5 > 0.25
                     THEN GREATEST(next_depth5 - depth5, 0) / depth5
                END AS replenishment_candidate
            FROM shifted
        )
        SELECT date, wind_code,
            SUM(ret_5m * ret_5m) AS rv_5m,
            SUM(CASE WHEN ret_5m IS NULL THEN NULL
                     WHEN ret_5m < 0 THEN ret_5m * ret_5m ELSE 0 END)
                AS downside_rv_5m,
            SUM(notional_5m * SIGN(ret_5m)) FILTER (
                WHERE ret_5m IS NOT NULL AND notional_5m >= 0
            ) AS direction_notional,
            SUM(notional_5m) FILTER (
                WHERE ret_5m IS NOT NULL AND notional_5m >= 0
            ) AS direction_total_notional,
            CORR(imbalance5, previous_imbalance5) FILTER (
                WHERE previous_bar = bar_id - 1
                  AND (session_id = 1 OR bar_id < 24)
            ) AS imbalance5_autocorr,
            AVG(replenishment_candidate) AS replenishment_candidate_mean,
            COUNT(ret_5m) AS valid_return_intervals
        FROM paired
        GROUP BY date, wind_code
    """)

    con.execute("""
        CREATE OR REPLACE TEMP TABLE daily_final AS
        SELECT d.*, b.spread_mean, p.spread_p90,
            b.depth5_mean, b.depth5_mean_sq,
            b.imbalance1_mean, b.imbalance5_mean,
            b.top_concentration_mean, b.slope_asymmetry_mean,
            b.microprice_deviation_mean,
            b.close30_positive_imbalance,
            b.spread_coverage_seconds, b.depth_coverage_seconds,
            f.rv_5m, f.downside_rv_5m,
            f.direction_notional, f.direction_total_notional,
            f.imbalance5_autocorr,
            f.replenishment_candidate_mean, f.valid_return_intervals
        FROM daily_base d
        LEFT JOIN daily_book b USING (date, wind_code)
        LEFT JOIN spread_p90 p USING (date, wind_code)
        LEFT JOIN daily_five f USING (date, wind_code)
    """)
    parquet_write(con, "daily_final", daily_path)

    for name in (
        "daily_base", "daily_book", "spread_hist", "spread_p90",
        "five_base", "daily_five", "daily_final",
    ):
        con.execute(f"DROP TABLE {name}")


if __name__ == "__main__":
    api = HfApi()
    revision = api.dataset_info(REPO).sha
    dates = trading_dates(api, revision)
    print(f"Dataset revision: {revision}")
    print(f"Processing {len(dates)} trading days")
    con = connect_hf()
    for date in tqdm(dates, desc="Extracting", unit="day"):
        extract_day(date, revision, con)
    con.close()
