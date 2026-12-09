from collections.abc import Sequence

from eif.features.rolling import build_price_rolling_query


MARKET_FEATURE_IDS = (
    "F49", "F50", "F51",
    "F53", "F54", "F55", "F56",
    "F63",
)


MARKET_SQL = """
WITH stock_rolling AS (

    {rolling_sql}

),

-- 1. Prepare individual stock observations
base AS (

    SELECT
        date,
        wind_code,
        session_idx,
        segment_id,

        CASE WHEN ISFINITE(log_return)
             THEN log_return
        END AS r,

        CASE WHEN close_adj > 0
                  AND ISFINITE(close_adj)
             THEN close_adj
        END AS p,

        CASE WHEN spread_mean >= 0
                  AND ISFINITE(spread_mean)
                  AND spread_coverage_seconds > 0
                  AND ISFINITE(spread_coverage_seconds)
             THEN spread_mean
        END AS spread

    FROM equity_price_history

),

-- 2. Calculate rolling price highs
price_windows AS (

    SELECT
        *,

        MAX(p) OVER w AS high20,
        COUNT(p) OVER w AS count20

    FROM base

    WINDOW w AS (
        PARTITION BY wind_code, segment_id
        ORDER BY session_idx
        RANGE BETWEEN 19 PRECEDING
                  AND CURRENT ROW
    )

),

-- 3. Assemble stock-level inputs
stock AS (

    SELECT
        p.*,
        f.F09 AS momentum20,
        f.F11 AS ma_deviation20,
        f.F35 AS amihud20,

        CASE WHEN count20 = 20
             THEN (p.p = high20)::DOUBLE
        END AS at_high20,

        CASE WHEN ISFINITE(f.F11)
             THEN (f.F11 > 0)::DOUBLE
        END AS above_ma20

    FROM price_windows AS p

    LEFT JOIN stock_rolling AS f
        USING (date, wind_code)

),

-- 4. Market-wide daily statistics
daily_market AS (

    SELECT
        date,

        AVG((r > 0)::DOUBLE) AS F49,

        AVG(at_high20) AS F50,

        AVG(above_ma20) AS F51,

        AVG(r) AS F53,

        STDDEV_SAMP(r) AS F54,

        MEDIAN(spread) AS F55,

        MEDIAN(amihud20) AS F56

    FROM stock

    GROUP BY date

),

-- 5. Cross-sectional momentum ranks
ranking AS (

    SELECT
        date,
        wind_code,

        RANK() OVER (
            PARTITION BY date
            ORDER BY momentum20
        ) AS minimum_rank,

        COUNT(*) OVER (
            PARTITION BY date, momentum20
        ) AS tie_count,

        COUNT(*) OVER (
            PARTITION BY date
        ) AS n_stocks

    FROM stock

    WHERE ISFINITE(momentum20)

),

percentiles AS (

    SELECT
        date,
        wind_code,

        CASE WHEN n_stocks >= 2
             THEN (
                 minimum_rank
                 + (tie_count - 1) / 2.0
                 - 1.0
             ) / (n_stocks - 1.0)
        END AS F63

    FROM ranking

)

-- 6. Assemble final stock-date feature panel
SELECT
    {select_clause}

FROM stock AS s

LEFT JOIN daily_market AS m
    ON s.date = m.date

LEFT JOIN percentiles AS q
    ON s.date = q.date
   AND s.wind_code = q.wind_code

{where_clause}
"""


def build_market_query(
    feature_ids: Sequence[str] = MARKET_FEATURE_IDS,
    date: int | None = None,
    wind_code: str | None = None,
    *,
    notional_to_cny: float,
) -> tuple[str, list]:

    feature_ids = list(feature_ids)

    if not feature_ids:
        raise ValueError("No features requested")

    if len(feature_ids) != len(set(feature_ids)):
        raise ValueError("Duplicate feature IDs requested")

    columns = ["s.date", "s.wind_code"]

    for fid in feature_ids:

        if fid not in MARKET_FEATURE_IDS:
            raise NotImplementedError(fid)

        source = "q" if fid == "F63" else "m"

        columns.append(f"{source}.{fid} AS {fid}")

    # Reuse existing stock-level calculations.
    # Do not filter the stock universe here.

    rolling_sql, params = build_price_rolling_query(
        ["F09", "F11", "F35"],
        notional_to_cny=notional_to_cny,
    )

    conditions = []

    if date is not None:
        conditions.append("s.date = ?")
        params.append(date)

    if wind_code is not None:
        conditions.append("s.wind_code = ?")
        params.append(wind_code)

    where_clause = (
        "WHERE " + " AND ".join(conditions)
        if conditions else ""
    )

    sql = MARKET_SQL.format(
        rolling_sql=rolling_sql,
        select_clause=",\n    ".join(columns),
        where_clause=where_clause,
    )

    return sql, params



# ==================================================
# CSI 300 benchmark features
# ==================================================

BENCHMARK_FEATURE_IDS = (
    "F45", "F46", "F47", "F48",
    "F57", "F58", "F59", "F60",
)


BENCHMARK_SQL = """

WITH calendar AS (

    -- Preserve benchmark history before the EIF start.
    -- Include EIF dates to detect missing benchmark data.

    SELECT
        date,
        ROW_NUMBER() OVER (
            ORDER BY date
        ) AS session_idx

    FROM (

        SELECT date
        FROM benchmark_daily

        UNION

        SELECT DISTINCT date
        FROM daily_primitives
        WHERE date IS NOT NULL

    )

),

-- ==================================================
-- 1. Validate benchmark prices
-- ==================================================

benchmark_base AS (

    SELECT
        c.date,
        c.session_idx,

        CASE WHEN b.index_close > 0
                  AND ISFINITE(b.index_close)
             THEN LN(b.index_close)
        END AS log_price

    FROM calendar AS c

    LEFT JOIN benchmark_daily AS b
        USING (date)

),

-- ==================================================
-- 2. Daily benchmark log return
-- ==================================================

benchmark_returns AS (

    SELECT
        *,

        log_price - LAG(log_price) OVER (
            ORDER BY session_idx
        ) AS r_m

    FROM benchmark_base

),

-- ==================================================
-- 3. F45-F48: Benchmark rolling features
-- ==================================================

benchmark_features AS (

    SELECT
        date,
        session_idx,

        r_m AS F45,

        CASE WHEN COUNT(r_m) OVER w5 = 5
             THEN SUM(r_m) OVER w5
        END AS F46,

        CASE WHEN COUNT(r_m) OVER w20 = 20
             THEN SUM(r_m) OVER w20
        END AS F47,

        CASE WHEN COUNT(r_m) OVER w20 = 20
             THEN STDDEV_SAMP(r_m) OVER w20
        END AS F48

    FROM benchmark_returns

    WINDOW

        w5 AS (
            ORDER BY session_idx
            RANGE BETWEEN 4 PRECEDING
                      AND CURRENT ROW
        ),

        w20 AS (
            ORDER BY session_idx
            RANGE BETWEEN 19 PRECEDING
                      AND CURRENT ROW
        )

),

-- ==================================================
-- 4. Synchronize stock and benchmark returns
-- ==================================================

paired AS (

    SELECT
        p.date,
        p.wind_code,
        p.segment_id,
        b.session_idx,

        CASE WHEN ISFINITE(p.log_return)
             THEN p.log_return
        END AS r,

        b.F45 AS r_m,

        b.F45,
        b.F46,
        b.F47,
        b.F48

    FROM equity_price_history AS p

    LEFT JOIN benchmark_features AS b
        USING (date)

),

-- ==================================================
-- 5. Rolling regression statistics
-- ==================================================

statistics AS (

    SELECT
        *,

        COUNT(r) OVER w20 AS count_r20,

        SUM(r) OVER w20 AS momentum20,

        COUNT(
            CASE WHEN r IS NOT NULL
                      AND r_m IS NOT NULL
                 THEN 1
            END
        ) OVER w60 AS count_pairs60,

        COVAR_SAMP(r, r_m) OVER w60
            AS covariance60,

        VAR_SAMP(r_m) OVER w60
            AS market_var60,

        VAR_SAMP(r) OVER w60
            AS stock_var60

    FROM paired

    WINDOW

        w AS (
            PARTITION BY wind_code, segment_id
            ORDER BY session_idx
        ),

        w20 AS (
            w RANGE BETWEEN 19 PRECEDING
                        AND CURRENT ROW
        ),

        w60 AS (
            w RANGE BETWEEN 59 PRECEDING
                        AND CURRENT ROW
        )

),

-- ==================================================
-- 6. F57-F60: Relative performance and risk
-- ==================================================

features AS (

    SELECT
        date,
        wind_code,

        F45,
        F46,
        F47,
        F48,

        r - r_m AS F57,

        CASE WHEN count_r20 = 20
             THEN momentum20 - F47
        END AS F58,

        CASE WHEN count_pairs60 = 60
                  AND market_var60 > 1e-12
                  AND ISFINITE(covariance60)
             THEN covariance60 / market_var60
        END AS F59,

        CASE WHEN count_pairs60 = 60
                  AND market_var60 > 1e-12
                  AND ISFINITE(covariance60)
                  AND ISFINITE(stock_var60)
             THEN SQRT(
                 GREATEST(
                     stock_var60
                     - covariance60 * covariance60
                       / market_var60,
                     0.0
                 )
             )
        END AS F60

    FROM statistics

)

-- ==================================================
-- 7. Final feature panel
-- ==================================================

SELECT
    {select_clause}

FROM features

{where_clause}

"""


# ==================================================
# Benchmark query builder
# ==================================================

def build_benchmark_query(
    feature_ids: Sequence[str] = BENCHMARK_FEATURE_IDS,
    date: int | None = None,
    wind_code: str | None = None,
) -> tuple[str, list]:

    feature_ids = list(feature_ids)

    if not feature_ids:
        raise ValueError("No features requested")

    if len(feature_ids) != len(set(feature_ids)):
        raise ValueError("Duplicate feature IDs requested")

    for fid in feature_ids:

        if fid not in BENCHMARK_FEATURE_IDS:
            raise NotImplementedError(fid)

    columns = [
        "date",
        "wind_code",
    ] + feature_ids

    conditions = []
    params = []

    if date is not None:

        conditions.append("date = ?")
        params.append(date)

    if wind_code is not None:

        conditions.append("wind_code = ?")
        params.append(wind_code)

    where_clause = (
        "WHERE " + " AND ".join(conditions)
        if conditions else ""
    )

    sql = BENCHMARK_SQL.format(
        select_clause=",\n    ".join(columns),
        where_clause=where_clause,
    )

    return sql, params



