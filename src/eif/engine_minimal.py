import pandas as pd

from eif.feature_registry import FeatureRegistry
from eif.features.daily import (
    get_daily_expressions,
    build_daily_query,
)
from eif.features.rolling import (
    PRICE_ROLLING_EXPRESSIONS,
    build_rolling_query,
    build_price_rolling_query,
)
from eif.features.intraday import build_f36_query
from eif.features.distribution import (
    get_prior_sessions,
    build_f37_query,
)
from eif.features.market import (
    build_market_query,
    build_benchmark_query,
)
from eif.universe import register_equity_view
from eif.price_history import register_price_history


# 1. Feature configuration

DEFERRED = {
    "F25", "F30", "F33", "F52",
    "F61", "F62", "F64"
}

ACTIVE = [
    fid for fid in FeatureRegistry().ids()
    if fid not in DEFERRED
]

KEYS = ["date", "wind_code"]


# 2. FeatureEngine

class FeatureEngine:

    def __init__(self, con):

        self.con = con

        self.options = dict(
            prev_close_verified=True,
            volume_to_shares=1.0,
            notional_to_cny=1.0,
        )

        register_equity_view(con)
        register_price_history(con)


    def compute(self, date) -> pd.DataFrame:

        con = self.con

        # Step 1: Establish the output rows

        panel = con.execute("""
            SELECT date, wind_code
            FROM equity_daily_primitives
            WHERE date = ?
        """, [date]).df()


        # Step 2: Generate SQL queries

        daily_ids = list(
            get_daily_expressions(**self.options)
        )

        daily_sql = build_daily_query(
            daily_ids,
            filter_by_date=True,
            **self.options
        )

        prior_sessions = get_prior_sessions(con, date)

        queries = [
            (daily_sql, [date]),

            build_rolling_query(
                ["F26", "F27"], date=date
            ),

            build_price_rolling_query(
                list(PRICE_ROLLING_EXPRESSIONS),
                date=date,
                notional_to_cny=1.0,
            ),

            build_f36_query(date=date),

            build_f37_query(date, prior_sessions),

            build_market_query(
                date=date,
                notional_to_cny=1.0
            ),

            build_benchmark_query(date=date),
        ]


        # Step 3: Execute and merge

        for sql, params in queries:

            features = con.execute(sql, params).df()

            panel = panel.merge(
                features,
                on=KEYS,
                how="left"
            )


        # Step 4: Organize the final panel

        panel = panel[KEYS + ACTIVE].copy()

        panel[ACTIVE] = panel[ACTIVE].astype("float64")

        panel[ACTIVE] = panel[ACTIVE].replace(
            [float("inf"), -float("inf")],
            float("nan")
        )

        return panel.sort_values(KEYS).reset_index(drop=True)