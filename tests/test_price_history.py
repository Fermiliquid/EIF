
from pathlib import Path
import math
import duckdb

from eif.catalog import DataCatalog
from eif.universe import register_equity_view
from eif.price_history import register_price_history
from eif.features.daily import build_daily_query

ROOT = Path(__file__).resolve().parents[1]


def test_synthetic():

    con = duckdb.connect(":memory:")

    try:

        con.execute("""
            CREATE TABLE daily_primitives (
                date INTEGER,
                wind_code VARCHAR,
                open DOUBLE,
                high DOUBLE,
                low DOUBLE,
                close DOUBLE,
                prev_close DOUBLE,
                volume DOUBLE
            )
        """)

        # date, close, prev_close, volume
        observations = [
            (1, 100, 100, 1000),
            (2, 110, 100, 1000),
            (3,  55,  55, 1000),  # Stock split
            # Session 4 is missing
            (5,  60,  55, 1000),
            (6,  66,  60, 1000),
            (7,  70, None, 1000), # Invalid reference
            (8,  77,  70, 1000),
            (9,  77,  77,    0),  # Nontrading
            (10, 80,  77, 1000),
        ]

        con.executemany("""
            INSERT INTO daily_primitives
            VALUES (?, '000001.SZ', ?, ?, ?, ?, ?, ?)
        """, [
            (d, c, c, c, c, p, v)
            for d, c, p, v in observations
        ])

        # ETF supplies the complete market calendar.
        # It must not enter the equity price history.
        con.execute("""
            INSERT INTO daily_primitives

            SELECT
                d, '159662.SZ',
                1, 1, 1, 1, 1, 1000

            FROM range(1, 11) AS r(d)
        """)

        register_equity_view(con)
        register_price_history(con)

        def read_results():
            return {
                row[0]: row[1:]
                for row in con.execute("""
                    SELECT
                        date,
                        log_return,
                        close_adj,
                        segment_id,
                        quality_flag
                    FROM equity_price_history
                    WHERE wind_code = '000001.SZ'
                    ORDER BY date
                """).fetchall()
            }

        result = read_results()

        # Initial price
        assert result[1][0] is None
        assert math.isclose(result[1][1], 100)

        # Ordinary return
        assert math.isclose(
            result[2][0], math.log(1.1)
        )
        assert math.isclose(result[2][1], 110)

        # Stock split
        assert math.isclose(result[3][0], 0)
        assert math.isclose(result[3][1], 110)
        assert result[3][2] == result[2][2]

        print("PASS: Corporate-action adjustment")

        # Missing session
        assert result[5][0] is None
        assert math.isclose(result[5][1], 100)
        assert result[5][2] != result[3][2]
        assert math.isclose(result[6][1], 110)

        print("PASS: Missing-session segmentation")

        # Invalid reference
        assert result[7][0] is None
        assert math.isclose(result[7][1], 100)
        assert math.isclose(result[8][1], 110)

        print("PASS: Invalid reference handling")

        # Nontrading observation
        assert result[9][0] is None
        assert result[9][1] is None
        assert result[10][0] is None
        assert math.isclose(result[10][1], 100)

        print("PASS: Nontrading observation")

        # Equity universe
        assert con.execute("""
            SELECT COUNT(*)
            FROM equity_price_history
        """).fetchone()[0] == len(observations)

        print("PASS: Equity universe")



        # Nontrivial OHLC values for session 2
        con.execute("""
            UPDATE daily_primitives
            SET open = 105, high = 112, low = 99
            WHERE date = 2
              AND wind_code = '000001.SZ'
        """)

        sql = build_daily_query(
            feature_ids=[
                "F01", "F02", "F03", "F04", "F05"
            ],
            prev_close_verified=True
        )

        rows = con.execute(sql).fetchall()

        features = {
            date: (f01, f02, f03, f04, f05)
            for date, code, f01, f02, f03, f04, f05
            in rows
        }

        expected = (
            math.log(105 / 100),
            math.log(112 / 100),
            math.log(99 / 100),
            math.log(110 / 100),
            math.log(110 / 105),
        )

        for actual, target in zip(features[2], expected):
            assert math.isclose(
                actual, target, abs_tol=1e-10
            )

        print("PASS: Exact F01-F04 calculation")

        # Return decomposition
        for f01, f02, f03, f04, f05 in features.values():

            if f04 is not None:
                assert math.isclose(
                    f04, f01 + f05,
                    abs_tol=1e-10
                )

                assert f03 <= min(f01, f04) + 1e-10
                assert f02 >= max(f01, f04) - 1e-10

        print("PASS: Return decomposition and OHLC bounds")

        # Invalid return transitions
        for date in [1, 5, 7, 9, 10]:
            assert features[date][:4] == (None,) * 4

        print("PASS: Invalid return propagation")

        # Date filtering must preserve historical context
        sql = build_daily_query(
            feature_ids=["F01", "F04"],
            filter_by_date=True,
            prev_close_verified=True
        )

        row = con.execute(sql, [2]).fetchone()

        assert math.isclose(row[2], expected[0])
        assert math.isclose(row[3], expected[3])

        print("PASS: Historical context preserved")




        # Append future information
        con.execute("""
            INSERT INTO daily_primitives
            VALUES (
                11, '000001.SZ',
                90, 90, 90, 90, 80, 1000
            )
        """)

        updated = read_results()

        for date in result:
            assert updated[date] == result[date]

        print("PASS: No future-data leakage")

    finally:
        con.close()


def test_real_data():

    catalog = DataCatalog(ROOT)

    try:

        catalog.register()
        con = catalog.con

        register_equity_view(con)
        register_price_history(con)

        df = con.execute("""
            SELECT
                date,
                wind_code,
                close,
                prev_close,
                log_return,
                close_adj,
                segment_id,
                quality_flag

            FROM equity_price_history

            WHERE wind_code = '002594.SZ'
              AND date BETWEEN 20250724 AND 20250801

            ORDER BY date
        """).df()

        print("\\n=== BYD CORPORATE ACTION TEST ===")
        print(df.to_string(index=False))

        event = df.loc[df["date"] == 20250729].iloc[0]
        previous = df.loc[df["date"] == 20250728].iloc[0]

        assert math.isclose(
            event["log_return"],
            math.log(111.42 / 111.01),
            rel_tol=1e-9
        )

        assert math.isclose(
            math.log(
                event["close_adj"] / previous["close_adj"]
            ),
            event["log_return"],
            rel_tol=1e-9
        )

        assert event["segment_id"] == previous["segment_id"]

        print("PASS: Real-data corporate action")

    finally:
        catalog.close()


if __name__ == "__main__":
    test_synthetic()
    test_real_data()
