from _collections_abc import Sequence
import math 
from eif.catalog import DataCatalog
from eif.feature_registry import FeatureRegistry
from pathlib import Path



# ==================================================
# 1. Mathematical definitions
# ==================================================

ROLLING_EXPRESSIONS = {

    # F26: Relative share volume
    "F26": """
        CASE
            WHEN volume_count20 = 20
                 AND volume_ma20 > 0
            THEN volume / volume_ma20
        END
    """,

    # F27: Relative traded notional
    "F27": """
        CASE
            WHEN notional_count20 = 20
                 AND notional_ma20 > 0
            THEN notional / notional_ma20
        END
    """,

    # F33: Normalized five-level depth
    # The parameter ? converts depth/notional
    # into consistent monetary units.
    "F33": """
        CASE
            WHEN notional_prev_count20 = 20
                 AND notional_prev_ma20 > 0
                 AND depth5_mean >= 0
            THEN (? * depth5_mean)
                 / notional_prev_ma20
        END
    """,
}


# ==================================================
# 2. Shared historical computation
# ==================================================

ROLLING_BASE_SQL = """

WITH calendar AS (

    SELECT
        date,
        ROW_NUMBER() OVER (
            ORDER BY date
        ) AS session_idx

    FROM (
        SELECT DISTINCT date
        FROM daily_primitives
        WHERE date IS NOT NULL
    )

),

base AS (

    SELECT
        p.date,
        p.wind_code,
        c.session_idx,

        CASE
            WHEN ISFINITE(p.volume)
                 AND p.volume >= 0
            THEN p.volume
        END AS volume,

        CASE
            WHEN ISFINITE(p.notional)
                 AND p.notional >= 0
            THEN p.notional
        END AS notional,

        CASE
            WHEN ISFINITE(p.depth5_mean)
                 AND p.depth5_mean >= 0
            THEN p.depth5_mean
        END AS depth5_mean

    FROM daily_primitives AS p

    INNER JOIN calendar AS c
        ON p.date = c.date

),

rolling AS (

    SELECT
        *,

        AVG(volume) OVER w_current
            AS volume_ma20,

        COUNT(volume) OVER w_current
            AS volume_count20,

        AVG(notional) OVER w_current
            AS notional_ma20,

        COUNT(notional) OVER w_current
            AS notional_count20,

        AVG(notional) OVER w_prior
            AS notional_prev_ma20,

        COUNT(notional) OVER w_prior
            AS notional_prev_count20

    FROM base

    WINDOW

        w_current AS (
            PARTITION BY wind_code
            ORDER BY session_idx
            RANGE BETWEEN
                19 PRECEDING AND CURRENT ROW
        ),

        w_prior AS (
            PARTITION BY wind_code
            ORDER BY session_idx
            RANGE BETWEEN
                20 PRECEDING AND 1 PRECEDING
        )

)

"""


# ==================================================
# 3. Query builder
# ==================================================

def build_rolling_query(
    feature_ids: Sequence[str],
    date: int | None = None,
    wind_code: str | None = None,
    depth_to_notional_scale: float | None = None,
) -> tuple[str, list]:

    """
    Generate SQL for rolling time-series features.

    Parameters
    ----------
    feature_ids:
        Requested feature IDs, e.g. ["F26", "F27"].

    date:
        Optional output trading date.

    wind_code:
        Optional output stock identifier.

    depth_to_notional_scale:
        Conversion factor for consistent depth
        and notional units. Required for F33.

    Returns
    -------
    sql:
        Complete DuckDB SQL query.

    params:
        Parameters corresponding to SQL placeholders.
    """

    registry = FeatureRegistry()
    feature_ids = list(feature_ids)

    # Validate requested features.
    if not feature_ids:
        raise ValueError("No features requested")

    if len(feature_ids) != len(set(feature_ids)):
        raise ValueError("Duplicate feature IDs requested")

    columns = [
        "date",
        "wind_code",
    ]

    params = []

    # Construct the SELECT expressions.
    for feature_id in feature_ids:

        registry.get(feature_id)

        if feature_id not in ROLLING_EXPRESSIONS:
            raise NotImplementedError(
                f"{feature_id}: "
                "rolling calculation is not implemented"
            )

        if feature_id == "F33":

            if (
                depth_to_notional_scale is None
                or not math.isfinite(
                    depth_to_notional_scale
                )
                or depth_to_notional_scale <= 0
            ):
                raise ValueError(
                    "F33 requires a validated positive "
                    "depth_to_notional_scale"
                )

            params.append(
                float(depth_to_notional_scale)
            )

        expression = ROLLING_EXPRESSIONS[feature_id]

        columns.append(
            f"({expression}) AS {feature_id}"
        )

    select_clause = ",\n    ".join(columns)

    # Output filters are applied AFTER rolling.
    conditions = []

    if date is not None:
        conditions.append("date = ?")
        params.append(date)

    if wind_code is not None:
        conditions.append("wind_code = ?")
        params.append(wind_code)

    where_clause = ""

    if conditions:
        where_clause = (
            "WHERE " + " AND ".join(conditions)
        )

    sql = ROLLING_BASE_SQL + f"""

    SELECT
        {select_clause}

    FROM rolling

    {where_clause}

    """

    return sql, params



# ==================================================
# Rolling price and momentum features
# ==================================================

PRICE_ROLLING_EXPRESSIONS = {

    "F06": """
        CASE WHEN count21 = 21
                  AND path20 > 0
             THEN ABS(p - p20) / path20
        END
    """,

    "F08": """
        CASE WHEN count6 = 6
             THEN LN(p / p5)
        END
    """,

    "F09": """
        CASE WHEN count21 = 21
             THEN LN(p / p20)
        END
    """,

    "F10": """
        CASE WHEN count61 = 61
             THEN LN(p / p60)
        END
    """,

    "F11": """
        CASE WHEN count20 = 20
                  AND ma20 > 0
             THEN LN(p / ma20)
        END
    """,


    "F14": """
        CASE WHEN count_r5 = 5
             THEN sd_r5
        END
    """,

    "F15": """
        CASE WHEN count_r20 = 20
             THEN sd_r20
        END
    """,

    "F18": """
        CASE WHEN count_g20 = 20
             THEN sd_g20
        END
    """,

    "F20": """
        CASE WHEN count_r60 = 60
                  AND min_r60 < max_r60
                  AND var_r60 > 0
             THEN list_avg([
                 POWER(x - mean_r60, 3)
                 FOR x IN returns60
             ]) / POWER(var_r60, 1.5)
        END
    """,

    "F21": """
        CASE WHEN count20 = 20
             THEN list_min([
                 LN(
                     prices20[j]
                     / list_max(list_slice(prices20, 1, j))
                 )
                 FOR j IN range(1, 21)
             ])
        END
    """,

    "F22": """
        CASE WHEN count_r20 = 20
                  AND count_pairs19 = 19
                  AND min_r19 < max_r19
                  AND min_prev19 < max_prev19
                  AND ISFINITE(corr19)
             THEN corr19
        END
    """,

    "F35": """
        CASE WHEN count_amihud20 = 20
             THEN (1000000.0 / ?) * amihud_ma20
        END
    """,
}


PRICE_ROLLING_SQL = """

WITH base AS (

    SELECT
        date,
        wind_code,
        session_idx,
        segment_id,

        CASE WHEN ISFINITE(log_return)
             THEN log_return
        END AS r,

        CASE WHEN ISFINITE(overnight_return)
             THEN overnight_return
        END AS g,

        CASE WHEN close_adj > 0
                  AND ISFINITE(close_adj)
             THEN close_adj
        END AS p,

        CASE
            WHEN ISFINITE(log_return)
                 AND notional > 0
                 AND ISFINITE(notional)
            THEN ABS(EXP(log_return) - 1.0) / notional
        END AS amihud_raw

    FROM equity_price_history

),

lagged AS (

    SELECT
        *,
        LAG(r, 1) OVER w AS r_prev,
        LAG(p, 1)  OVER w AS p1,
        LAG(p, 5)  OVER w AS p5,
        LAG(p, 20) OVER w AS p20,
        LAG(p, 60) OVER w AS p60

    FROM base

    WINDOW w AS (
        PARTITION BY wind_code, segment_id
        ORDER BY session_idx
    )

),

rolling AS (

    SELECT
        *,

        -- Volatility
        COUNT(r) OVER w4 AS count_r5,
        COUNT(r) OVER w19 AS count_r20,
        COUNT(g) OVER w19 AS count_g20,

        STDDEV_SAMP(r) OVER w4 AS sd_r5,
        STDDEV_SAMP(r) OVER w19 AS sd_r20,
        STDDEV_SAMP(g) OVER w19 AS sd_g20,

        -- Skewness
        COUNT(r) OVER w59 AS count_r60,
        AVG(r) OVER w59 AS mean_r60,
        VAR_POP(r) OVER w59 AS var_r60,
        MIN(r) OVER w59 AS min_r60,
        MAX(r) OVER w59 AS max_r60,
        LIST(r) OVER w59 AS returns60,

        -- Maximum drawdown
        LIST(p) OVER w19 AS prices20,

        -- Amuhud
        COUNT(amihud_raw) OVER w19 AS count_amihud20,
        AVG(amihud_raw) OVER w19 AS amihud_ma20,


        -- Autocorrelation
        COUNT(
            CASE WHEN r IS NOT NULL
                      AND r_prev IS NOT NULL
                 THEN 1
            END
        ) OVER w18 AS count_pairs19,

        CORR(r, r_prev) OVER w18 AS corr19,

        MIN(r) OVER w18 AS min_r19,
        MAX(r) OVER w18 AS max_r19,

        MIN(r_prev) OVER w18 AS min_prev19,
        MAX(r_prev) OVER w18 AS max_prev19,

        COUNT(p) OVER w5  AS count6,
        COUNT(p) OVER w19 AS count20,
        COUNT(p) OVER w20 AS count21,
        COUNT(p) OVER w60 AS count61,

        AVG(p) OVER w19 AS ma20,

        SUM(ABS(p - p1)) OVER w19 AS path20

    FROM lagged

    WINDOW

        w AS (
            PARTITION BY wind_code, segment_id
            ORDER BY session_idx
        ),

        w4 AS (
            w RANGE BETWEEN 4 PRECEDING
                        AND CURRENT ROW
        ),

        w18 AS (
            w RANGE BETWEEN 18 PRECEDING
                        AND CURRENT ROW
        ),

        w59 AS (
            w RANGE BETWEEN 59 PRECEDING
                        AND CURRENT ROW
        ),        
    
        w5 AS (
            w RANGE BETWEEN 5 PRECEDING
                        AND CURRENT ROW
        ),

        w19 AS (
            w RANGE BETWEEN 19 PRECEDING
                        AND CURRENT ROW
        ),

        w20 AS (
            w RANGE BETWEEN 20 PRECEDING
                        AND CURRENT ROW
        ),

        w60 AS (
            w RANGE BETWEEN 60 PRECEDING
                        AND CURRENT ROW
        )

)

"""


def build_price_rolling_query(
    feature_ids: Sequence[str],
    date: int | None = None,
    wind_code: str | None = None,
    *,
    notional_to_cny: float | None = None,
) -> tuple[str, list]:

    registry = FeatureRegistry()
    feature_ids = list(feature_ids)

    if not feature_ids:
        raise ValueError("No features requested")

    if len(feature_ids) != len(set(feature_ids)):
        raise ValueError("Duplicate feature IDs requested")

    columns = ["date", "wind_code"]
    
    
    params = []
    for fid in feature_ids:
        if fid == "F35":
            if (
                notional_to_cny is None
                or not math.isfinite(notional_to_cny)
                or notional_to_cny <= 0
            ):
                raise ValueError(
                    "F35 requires a validated notional_to_cny"
                )

            params.append(float(notional_to_cny))

        registry.get(fid)

        if fid not in PRICE_ROLLING_EXPRESSIONS:
            raise NotImplementedError(fid)

        expression = PRICE_ROLLING_EXPRESSIONS[fid]

        columns.append(f"({expression}) AS {fid}")

    conditions = []
    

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

    select_clause = ",\n    ".join(columns)

    sql = PRICE_ROLLING_SQL + f"""
        SELECT
            {select_clause}
        FROM rolling
        {where_clause}
    """

    return sql, params

