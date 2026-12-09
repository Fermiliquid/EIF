

F36_SQL = """
WITH RECURSIVE target AS (

    SELECT date, wind_code
    FROM equity_daily_primitives
    {where_clause}

),

base AS (

    SELECT
        s.date,
        s.wind_code,
        s.session_id,
        s.bar_id,

        CASE WHEN s.depth5 > 0
                  AND ISFINITE(s.depth5)
                  AND s.depth_age_seconds BETWEEN 0 AND 30
             THEN s.depth5
        END AS d

    FROM intraday_5min AS s

    INNER JOIN target AS t
        USING (date, wind_code)

    WHERE s.session_id IN (1, 2)
      AND s.bar_id BETWEEN 0 AND 24

      -- Preserve the closing-auction convention
      AND NOT (s.session_id = 2 AND s.bar_id = 24)

),

shifted AS (

    SELECT
        *,

        LAG(d) OVER w AS d_prev,
        LEAD(d) OVER w AS d_next,

        LAG(bar_id) OVER w AS bar_prev,
        LEAD(bar_id) OVER w AS bar_next

    FROM base

    WINDOW w AS (
        PARTITION BY date, wind_code, session_id
        ORDER BY bar_id
    )

),

candidates AS (

    SELECT
        date,
        wind_code,
        session_id,
        bar_id,

        GREATEST(d_next - d, 0.0) / d
            AS recovery

    FROM shifted

    WHERE d_prev > 0
      AND d > 0
      AND d_next > 0
      AND bar_prev = bar_id - 1
      AND bar_next = bar_id + 1
      AND (d_prev - d) / d_prev > 0.25

),

ordered AS MATERIALIZED (

    SELECT
        *,

        ROW_NUMBER() OVER w AS rn,

        MIN(bar_id) OVER (
            w RANGE BETWEEN 3 FOLLOWING
                        AND UNBOUNDED FOLLOWING
        ) AS next_candidate_bar

    FROM candidates

    WINDOW w AS (
        PARTITION BY date, wind_code, session_id
        ORDER BY bar_id
    )

),

-- Select nonoverlapping events recursively
selected AS (

    SELECT *
    FROM ordered
    WHERE rn = 1

    UNION ALL

    SELECT c.*

    FROM selected AS s

    INNER JOIN ordered AS c
        ON c.date = s.date
       AND c.wind_code = s.wind_code
       AND c.session_id = s.session_id
       AND c.bar_id = s.next_candidate_bar

),

aggregated AS (

    SELECT
        date,
        wind_code,
        AVG(recovery) AS F36

    FROM selected
    GROUP BY date, wind_code

)

SELECT
    t.date,
    t.wind_code,
    a.F36

FROM target AS t

LEFT JOIN aggregated AS a
    USING (date, wind_code)
"""


def build_f36_query(
    date: int | None = None,
    wind_code: str | None = None,
) -> tuple[str, list]:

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

    sql = F36_SQL.format(
        where_clause=where_clause
    )

    return sql, params