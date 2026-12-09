
from duckdb import DuckDBPyConnection


PRICE_HISTORY_SQL = """
WITH calendar AS (

    SELECT
        date,
        ROW_NUMBER() OVER (ORDER BY date) AS session_idx

    FROM (
        SELECT DISTINCT date
        FROM daily_primitives
        WHERE date IS NOT NULL
    )

),

-- 1. Validate individual daily observations
base AS (

    SELECT
        p.*,
        c.session_idx,

        COALESCE(
            open > 0 AND high > 0
            AND low > 0 AND close > 0
            AND ISFINITE(open)
            AND ISFINITE(high)
            AND ISFINITE(low)
            AND ISFINITE(close)
            AND high >= low
            AND open BETWEEN low AND high
            AND close BETWEEN low AND high,
            FALSE
        ) AS valid_ohlc,

        COALESCE(
            volume > 0 AND ISFINITE(volume),
            FALSE
        ) AS valid_volume,

        COALESCE(
            prev_close > 0 AND ISFINITE(prev_close),
            FALSE
        ) AS valid_reference

    FROM equity_daily_primitives AS p

    JOIN calendar AS c USING (date)

),

-- 2. Retrieve historical information
history AS (

    SELECT
        *,
        LAG(close) OVER w AS previous_actual_close,
        LAG(session_idx) OVER w AS previous_session_idx,
        LAG(valid_ohlc AND valid_volume) OVER w
            AS previous_valid_price

    FROM base

    WINDOW w AS (
        PARTITION BY wind_code
        ORDER BY session_idx
    )

),

-- 3. Validate each return transition
classified AS (

    SELECT
        *,

        CASE
            WHEN NOT valid_ohlc
                THEN 'invalid_ohlc'
            WHEN NOT valid_volume
                THEN 'nontrading_or_invalid_volume'
            WHEN previous_session_idx IS NULL
                THEN 'first_observation'
            WHEN previous_session_idx != session_idx - 1
                THEN 'missing_session'
            WHEN NOT previous_valid_price
                THEN 'invalid_previous_price'
            WHEN NOT valid_reference
                THEN 'invalid_reference'
            ELSE 'valid'
        END AS quality_flag

    FROM history

),

-- 4. Calculate returns and segment identifiers
returns AS (

    SELECT
        *,

        quality_flag = 'valid' AS is_valid_return,

        CASE WHEN quality_flag = 'valid'
            THEN LN(close / prev_close)
        END AS log_return,

        CASE WHEN quality_flag = 'valid'
            THEN LN(open / prev_close)
        END AS overnight_return,

        CASE WHEN valid_ohlc AND valid_volume
            THEN LN(close / open)
        END AS intraday_return,

        SUM(
            CASE WHEN quality_flag = 'valid'
                 THEN 0 ELSE 1 END
        ) OVER (
            PARTITION BY wind_code
            ORDER BY session_idx
            ROWS BETWEEN UNBOUNDED PRECEDING
                     AND CURRENT ROW
        ) AS segment_id

    FROM classified

),

-- 5. Reconstruct adjusted closing prices
adjusted AS (

    SELECT
        *,

        CASE WHEN valid_ohlc AND valid_volume
            THEN 100.0 * EXP(
                SUM(COALESCE(log_return, 0.0)) OVER (
                    PARTITION BY wind_code, segment_id
                    ORDER BY session_idx
                    ROWS BETWEEN UNBOUNDED PRECEDING
                             AND CURRENT ROW
                )
            )
        END AS close_adj

    FROM returns

),

-- 6. Calculate daily adjustment factors
factors AS (

    SELECT
        *,

        CASE WHEN close_adj IS NOT NULL
            THEN close_adj / close
        END AS adjustment_factor

    FROM adjusted

)

SELECT
    *,

    open * adjustment_factor AS open_adj,
    high * adjustment_factor AS high_adj,
    low  * adjustment_factor AS low_adj,

    ABS(log_return) > LN(1.2)
        AS is_extreme_return,

    ABS(log_return) > LN(1.5)
        AS is_severe_return

FROM factors
"""


def register_price_history(con: DuckDBPyConnection) -> None:
    """Register provisional corporate-action-consistent
    equity price histories.
    """

    con.execute(
        "CREATE OR REPLACE TEMP VIEW equity_price_history AS "
        + PRICE_HISTORY_SQL
    )


