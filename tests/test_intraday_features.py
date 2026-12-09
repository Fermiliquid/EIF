import math

import duckdb

from eif.features.intraday import build_f36_query


def test_synthetic():

    con = duckdb.connect(":memory:")

    try:

        con.execute("""
            CREATE TABLE equity_daily_primitives (
                date INTEGER,
                wind_code VARCHAR
            )
        """)

        con.execute("""
            CREATE TABLE intraday_5min (
                date INTEGER,
                wind_code VARCHAR,
                session_id INTEGER,
                bar_id INTEGER,
                depth5 DOUBLE,
                depth_age_seconds DOUBLE
            )
        """)

        def insert_depth(
            stock, depths, session=1, bars=None
        ):

            if bars is None:
                bars = range(len(depths))

            con.executemany("""
                INSERT INTO intraday_5min
                VALUES (1, ?, ?, ?, ?, 0)
            """, [
                (stock, session, bar, depth)
                for bar, depth in zip(bars, depths)
            ])

        con.executemany("""
            INSERT INTO equity_daily_primitives
            VALUES (1, ?)
        """, [(s,) for s in "ABCDEFGHI"])

        # A: Overlapping events
        insert_depth(
            "A", [100, 70, 40, 80, 100, 70, 105]
        )

        # B: No contraction event
        insert_depth("B", [100, 100, 100])

        # C: Missing intermediate bar
        insert_depth(
            "C", [100, 60, 90], bars=[0, 1, 3]
        )

        # D: Contraction across session boundary
        insert_depth("D", [100, 60], session=1)
        insert_depth("D", [90], session=2)

        # E: Depth scale invariance
        insert_depth(
            "E", [1000, 700, 400, 800, 1000, 700, 1050]
        )

        # F: Exactly 25% contraction
        insert_depth("F", [100, 75, 100])

        # G: Valid event with no recovery
        insert_depth("G", [100, 60, 50])

        # H: Recovery during excluded auction bar
        insert_depth(
            "H", [100, 60, 90],
            session=2, bars=[22, 23, 24]
        )

        # I: No intraday observations

        sql, params = build_f36_query()

        rows = con.execute(sql, params).fetchall()

        result = {
            stock: f36
            for date, stock, f36 in rows
        }

        assert len(rows) == len(result) == 9

        assert math.isclose(result["A"], 0.25)
        print("PASS: Nonoverlapping event selection")

        assert result["B"] is None
        print("PASS: No qualifying event")

        assert result["C"] is None
        print("PASS: Missing bar handling")

        assert result["D"] is None
        print("PASS: Session isolation")

        assert math.isclose(result["E"], result["A"])
        print("PASS: Depth scale invariance")

        assert result["F"] is None
        print("PASS: Strict contraction threshold")

        assert result["G"] == 0.0
        print("PASS: Valid zero recovery")

        assert result["H"] is None
        print("PASS: Closing-auction exclusion")

        assert result["I"] is None
        print("PASS: Missing intraday observations")

        sql, params = build_f36_query(
            date=1, wind_code="A"
        )

        rows = con.execute(sql, params).fetchall()

        assert len(rows) == 1
        assert math.isclose(rows[0][2], 0.25)

        print("PASS: Output filtering")

        print("\nAll F36 tests passed.")

    finally:
        con.close()


if __name__ == "__main__":
    test_synthetic()