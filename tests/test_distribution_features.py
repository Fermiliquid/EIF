from pathlib import Path
import math

import duckdb

from eif.catalog import DataCatalog
from eif.universe import register_equity_view

from eif.features.distribution import (
    get_prior_sessions,
    build_f37_query,
)


ROOT = Path(__file__).resolve().parents[1]


# ==================================================
# 1. Synthetic mathematical test
# ==================================================

def test_synthetic():

    con = duckdb.connect(":memory:")

    try:

        # Two equities and one ETF.
        # Artificial trading sessions 1-22.

        con.execute("""
            CREATE TABLE daily_primitives AS

            SELECT
                k AS date,
                wind_code

            FROM range(1, 23) AS r(k)

            CROSS JOIN (
                VALUES
                    ('000001.SZ'),
                    ('600000.SH'),
                    ('159662.SZ')
            ) AS s(wind_code)
        """)

        # Historical distribution:
        #
        # spread = 0.01, duration = 3 seconds
        # spread = 0.02, duration = 1 second
        #
        # Weighted q75 = 0.01.

        con.execute("""
            CREATE TABLE spread_distribution AS

            SELECT
                d.date,
                d.wind_code,

                CAST(s.spread AS DOUBLE)
                    AS spread,

                CAST(s.observed_seconds AS DOUBLE)
                    AS observed_seconds

            FROM daily_primitives AS d

            CROSS JOIN (
                VALUES
                    (0.01, 3.0),
                    (0.02, 1.0)
            ) AS s(spread, observed_seconds)

            WHERE d.date BETWEEN 2 AND 21

            AND NOT (
                d.wind_code = '600000.SH'
                AND d.date = 5
            )
        """)
            # Add an extreme observation outside
            # the required historical window.

        con.execute("""
            INSERT INTO spread_distribution
            VALUES
                (1, '000001.SZ', 0.001, 1000.0)
        """)

        # Today's spread distribution.
        #
        # 2 seconds at 0.01
        # 5 seconds at 0.02
        # 3 seconds at 0.03
        #
        # F37 = (5 + 3) / 10 = 0.8.

        con.execute("""
            INSERT INTO spread_distribution
            VALUES
                (22, '000001.SZ', 0.01, 2.0),
                (22, '000001.SZ', 0.02, 5.0),
                (22, '000001.SZ', 0.03, 3.0),
                (22, '600000.SH', 0.02, 5.0),
                (22, '159662.SZ', 0.02, 5.0)
        """)

        register_equity_view(con)

        prior_sessions = get_prior_sessions(
            con,
            date=22,
        )

        assert prior_sessions == list(range(2, 22))

        print("PASS: Correct historical sessions")

        sql, params = build_f37_query(
            date=22,
            prior_sessions=prior_sessions,
        )

        rows = con.execute(sql, params).fetchall()

        results = {
            code: f37
            for date, code, f37 in rows
        }

        # Test weighted quantile, strict threshold
        # and exclusion of observations on day 1.

        assert math.isclose(
            results["000001.SZ"],
            0.8,
            rel_tol=1e-10,
        )

        print("PASS: Exact F37 calculation")

        # Company has only 19 valid historical days.

        assert results["600000.SH"] is None

        print("PASS: Insufficient historical coverage")

        # ETF must not appear in the output.

        assert "159662.SZ" not in results

        print("PASS: ETF excluded")

        assert len(results) == 2

        print("PASS: Equity universe")

    finally:

        con.close()


# ==================================================
# 2. Real-data test
# ==================================================

def test_real_data():

    catalog = DataCatalog(ROOT)

    try:

        catalog.register()

        con = catalog.con

        register_equity_view(con)

        date = 20261119
        wind_code = "000001.SZ"

        prior_sessions = get_prior_sessions(
            con,
            date=date,
        )

        print("\n=== HISTORICAL TRADING DATES ===")
        print(prior_sessions)

        assert len(prior_sessions) == 20

        sql, params = build_f37_query(
            date=date,
            prior_sessions=prior_sessions,
            wind_code=wind_code,
        )

        df = con.execute(sql, params).df()

        print("\n=== F37 RESULT ===")
        print(df.to_string(index=False))

        assert len(df) == 1

        assert not df.duplicated(
            ["date", "wind_code"]
        ).any()

        valid = df["F37"].dropna()

        assert len(valid) == 1

        assert valid.between(
            0.0, 1.0
        ).all()

        print("\nPASS: Real-data F37 validation")

    finally:

        catalog.close()


if __name__ == "__main__":

    test_synthetic()
    test_real_data()