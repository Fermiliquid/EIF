from collections.abc import Sequence

from duckdb import DuckDBPyConnection


# ==================================================
# 1. Historical trading calendar
# ==================================================

def get_prior_sessions(
    con: DuckDBPyConnection,
    date: int,
) -> list[int]:
    """
    Return up to 20 trading sessions strictly
    preceding the target date.
    """

    rows = con.execute("""
        SELECT DISTINCT date

        FROM daily_primitives

        WHERE date <= ?

        ORDER BY date DESC
        LIMIT 21

    """, [date]).fetchall()

    if not rows or rows[0][0] != date:
        raise ValueError(
            f"{date} is not an available trading date"
        )

    # Exclude the current trading date.
    prior_sessions = [
        row[0] for row in rows[1:]
    ]

    return sorted(prior_sessions)


# ==================================================
# 2. F37 query builder
# ==================================================

def build_f37_query(
    date: int,
    prior_sessions: Sequence[int],
    wind_code: str | None = None,
) -> tuple[str, list]:
    """
    Generate SQL for the high-spread time fraction.

    Parameters
    ----------
    date:
        Target trading date.

    prior_sessions:
        Previous trading sessions obtained from
        get_prior_sessions().

    wind_code:
        Optional stock identifier.

    Returns
    -------
    sql:
        Complete DuckDB query.

    params:
        SQL parameter values.
    """

    prior_sessions = sorted(prior_sessions)

    if len(prior_sessions) > 20:
        raise ValueError(
            "F37 requires at most 20 prior sessions"
        )

    if len(prior_sessions) != len(set(prior_sessions)):
        raise ValueError("Duplicate historical dates")

    if any(d >= date for d in prior_sessions):
        raise ValueError(
            "Historical dates must precede target date"
        )

    history_start = min(
        prior_sessions,
        default=date,
    )

    # Target-date parameters.
    params = [date]

    stock_filter = ""

    if wind_code is not None:
        stock_filter = "AND wind_code = ?"
        params.append(wind_code)

    # Historical and current spread parameters.
    params.extend([
        history_start,
        date,
        prior_sessions,
        date,
    ])

    sql = f"""

    WITH target AS (

        SELECT
            date,
            wind_code

        FROM equity_daily_primitives

        WHERE date = ?
        {stock_filter}

    ),

    history AS (

        SELECT
            s.date,
            s.wind_code,
            s.spread,
            s.observed_seconds

        FROM spread_distribution AS s

        INNER JOIN target AS t
            ON s.wind_code = t.wind_code

        WHERE s.date >= ?
          AND s.date < ?

          AND s.date IN (
              SELECT UNNEST(
                  CAST(? AS INTEGER[])
              )
          )

          AND s.spread > 0
          AND s.observed_seconds > 0
          AND ISFINITE(s.spread)
          AND ISFINITE(s.observed_seconds)

    ),

    history_coverage AS (

        SELECT
            wind_code,
            COUNT(DISTINCT date) AS n_days

        FROM history

        GROUP BY wind_code

    ),

    pooled AS (

        SELECT
            h.wind_code,
            h.spread,

            SUM(h.observed_seconds)
                AS weight

        FROM history AS h

        INNER JOIN history_coverage AS c
            USING (wind_code)

        WHERE c.n_days = 20

        GROUP BY
            h.wind_code,
            h.spread

    ),

    weighted_cdf AS (

        SELECT
            wind_code,
            spread,
            weight,

            SUM(weight) OVER (

                PARTITION BY wind_code
                ORDER BY spread

                ROWS BETWEEN
                    UNBOUNDED PRECEDING
                    AND CURRENT ROW

            ) AS cumulative_weight,

            SUM(weight) OVER (
                PARTITION BY wind_code
            ) AS total_weight

        FROM pooled

    ),

    threshold AS (

        SELECT
            wind_code,

            MIN(spread) FILTER (
                WHERE cumulative_weight
                    >= 0.75 * total_weight
            ) AS spread_q75

        FROM weighted_cdf

        GROUP BY wind_code

    ),

    today AS (

        SELECT
            s.wind_code,

            SUM(
                CASE
                    WHEN s.spread > h.spread_q75
                    THEN s.observed_seconds
                    ELSE 0.0
                END
            )
            /
            SUM(s.observed_seconds) AS F37

        FROM spread_distribution AS s

        INNER JOIN threshold AS h
            USING (wind_code)

        WHERE s.date = ?
          AND s.spread > 0
          AND s.observed_seconds > 0
          AND ISFINITE(s.spread)
          AND ISFINITE(s.observed_seconds)

        GROUP BY s.wind_code

    )

    SELECT
        t.date,
        t.wind_code,
        a.F37

    FROM target AS t

    LEFT JOIN today AS a
        USING (wind_code)

    """

    return sql, params
