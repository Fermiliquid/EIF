
import math

from collections.abc import Sequence

from eif.feature_registry import FeatureRegistry


# ==================================================
# 1. Directly computable daily features
# ==================================================

DAILY_EXPRESSIONS = {

    # -----------------------------
    # Price and volatility
    # -----------------------------

    # Intraday log return
    "F05": """
        CASE
            WHEN open > 0 AND close > 0
                 AND ISFINITE(open)
                 AND ISFINITE(close)
            THEN LN(close / open)
        END
    """,

    # Close location value
    "F07": """
        CASE
            WHEN high > low
                 AND close BETWEEN low AND high
            THEN (2.0 * close - high - low)
                 / (high - low)
        END
    """,

    # Daily log range
    "F13": """
        CASE
            WHEN high >= low AND low > 0
            THEN LN(high / low)
        END
    """,

    # Intraday realized volatility
    "F16": """
        CASE
            WHEN valid_return_intervals > 0
                 AND rv_5m >= 0
            THEN SQRT(rv_5m)
        END
    """,

    # Intraday downside variation
    "F17": """
        CASE
            WHEN valid_return_intervals > 0
                 AND downside_rv_5m >= 0
            THEN SQRT(downside_rv_5m)
        END
    """,

    # Intraday downside share
    "F19": """
        CASE
            WHEN rv_5m > 0
            THEN downside_rv_5m / rv_5m
        END
    """,

    # -----------------------------
    # Trading activity
    # -----------------------------

    # Late-session activity share
    "F28": """
        CASE
            WHEN notional > 0
                 AND ISFINITE(notional)
                 AND ISFINITE(close30_notional)
                 AND close30_notional
                     BETWEEN 0 AND notional
            THEN close30_notional / notional
        END
    """,

    # Intraday volume-direction pressure
    "F29": """
        CASE
            WHEN direction_total_notional > 0
                 AND ISFINITE(direction_notional)
                 AND ISFINITE(direction_total_notional)
                 AND ABS(direction_notional)
                     <= direction_total_notional * (1 + 1e-10)
            THEN direction_notional
                 / direction_total_notional
        END
    """,

    # -----------------------------
    # Liquidity
    # -----------------------------

    "F31": "spread_mean",

    "F32": "spread_p90",

    # Depth coefficient of variation
    "F34": """
        CASE
            WHEN depth5_mean > 0
                 AND depth5_mean_sq IS NOT NULL
            THEN SQRT(
                GREATEST(
                    depth5_mean_sq
                    - depth5_mean * depth5_mean,
                    0.0
                )
            ) / depth5_mean
        END
    """,

    # -----------------------------
    # Order-book microstructure
    # -----------------------------

    "F38": "imbalance1_mean",

    "F39": "imbalance5_mean",

    "F40": "imbalance5_autocorr",

    "F41": "close30_positive_imbalance",

    "F42": "top_concentration_mean",

    "F43": "slope_asymmetry_mean",

    "F44": "microprice_deviation_mean",
}


# ==================================================
# 2. Conditional price features
# ==================================================
#
# Enable these only after confirming that prev_close
# provides a corporate-action-consistent reference
# for the adjusted daily price ratios.
# ==================================================


PRICE_EXPRESSIONS = {

    # F01: Normalized open
    "F01": "overnight_return",

    # F02: Normalized high
    "F02": """
        CASE WHEN is_valid_return
            THEN LN(high / prev_close)
        END
    """,

    # F03: Normalized low
    "F03": """
        CASE WHEN is_valid_return
            THEN LN(low / prev_close)
        END
    """,

    # F04: Daily log return
    "F04": "log_return",
}


# ==================================================
# 3. Construct the available expression library
# ==================================================

def get_daily_expressions(
    *,
    prev_close_verified: bool = False,
    volume_to_shares: float | None = None,
    notional_to_cny: float | None = None,
) -> dict[str, str]:

    """
    Return all daily SQL expressions supported by
    the supplied data conventions.

    Parameters
    ----------
    prev_close_verified:
        Whether prev_close has been verified as
        corporate-action-consistent.

    volume_to_shares:
        Conversion factor from stored volume
        to number of shares.

    notional_to_cny:
        Conversion factor from stored notional
        to CNY.

    Returns
    -------
    dict[str, str]:
        Feature ID -> SQL expression.
    """

    # Create a copy so the original dictionary
    # remains unchanged.

    expressions = DAILY_EXPRESSIONS.copy()

    # Enable adjusted-reference price features.

    if prev_close_verified:
        expressions.update(PRICE_EXPRESSIONS)

    # Validate unit conversion factors.

    for name, scale in (
        ("volume_to_shares", volume_to_shares),
        ("notional_to_cny", notional_to_cny),
    ):
        if scale is not None:
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError(
                    f"{name} must be finite and positive"
                )

    # -----------------------------
    # F23: Log daily share volume
    # -----------------------------

    if volume_to_shares is not None:

        v_scale = float(volume_to_shares)

        expressions["F23"] = f"""
            CASE
                WHEN volume >= 0
                     AND ISFINITE(volume)
                THEN LN(1.0 + volume * {v_scale})
            END
        """

    # -----------------------------
    # F24: Log daily traded notional
    # -----------------------------

    if notional_to_cny is not None:

        a_scale = float(notional_to_cny)

        expressions["F24"] = f"""
            CASE
                WHEN notional >= 0
                     AND ISFINITE(notional)
                THEN LN(1.0 + notional * {a_scale})
            END
        """

    # -----------------------------
    # F12: Close versus VWAP
    # -----------------------------

    if (
        volume_to_shares is not None
        and notional_to_cny is not None
    ):

        v_scale = float(volume_to_shares)
        a_scale = float(notional_to_cny)

        vwap = (
            f"(notional * {a_scale}) "
            f"/ NULLIF(volume * {v_scale}, 0)"
        )

        expressions["F12"] = f"""
            CASE
                WHEN close > 0
                     AND volume > 0
                     AND notional > 0
                     AND low > 0
                     AND close BETWEEN low AND high
                     AND ISFINITE(close)
                     AND ISFINITE(volume)
                     AND ISFINITE(notional)
                     AND ISFINITE(low)
                     AND ISFINITE(high)
                     AND ({vwap}) BETWEEN
                         low - 0.01 AND high + 0.01
                THEN LN(close / ({vwap}))
            END
        """

    return expressions


# ==================================================
# 4. Generate the complete SQL query
# ==================================================

def build_daily_query(
    feature_ids: Sequence[str],
    filter_by_date: bool = False,
    *,
    prev_close_verified: bool = False,
    volume_to_shares: float | None = None,
    notional_to_cny: float | None = None,
) -> str:

    """
    Generate SQL for requested daily features.

    Returns
    -------
    str:
        Complete SQL query for DuckDB.
    """

    registry = FeatureRegistry()

    feature_ids = list(feature_ids)

    if not feature_ids:
        raise ValueError("No features requested")

    if len(feature_ids) != len(set(feature_ids)):
        raise ValueError(
            "Duplicate feature IDs requested"
        )

    # Obtain the currently available expressions.

    expressions = get_daily_expressions(
        prev_close_verified=prev_close_verified,
        volume_to_shares=volume_to_shares,
        notional_to_cny=notional_to_cny,
    )

    columns = [
        "date",
        "wind_code",
    ]

    for feature_id in feature_ids:

        # Validate the feature identity.

        registry.get(feature_id=feature_id)

        # Validate implementation availability.

        if feature_id not in expressions:
            raise NotImplementedError(
                f"{feature_id}: daily calculation "
                "is unavailable under the supplied "
                "data conventions"
            )

        expression = expressions[feature_id]

        columns.append(
            f"({expression}) AS {feature_id}"
        )

    select_clause = ",\n    ".join(columns)

    where_clause = (
        "WHERE date = ?"
        if filter_by_date
        else ""
    )


    source = (
        "equity_price_history"
        if any(fid in PRICE_EXPRESSIONS for fid in feature_ids)
        else "daily_primitives"
    )

    return f"""
        SELECT
            {select_clause}
        FROM {source}
        {where_clause}
    """

