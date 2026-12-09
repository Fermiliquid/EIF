import math
import duckdb

from eif.features.daily import build_daily_query


def test_unit_features():

    con = duckdb.connect(":memory:")

    try:

        con.execute("""
            CREATE TABLE daily_primitives AS

            SELECT *
            FROM (
                VALUES
                    (1, 'A', 11.0, 9.0, 11.0, 1000.0, 10000.0),
                    (2, 'A', 11.0, 9.0, 11.0, 1000.0, 20000.0),
                    (3, 'A', 11.0, 9.0, 11.0, 0.0, 0.0)
            ) AS t(
                date, wind_code, close, low, high,
                volume, notional
            )
        """)

        sql = build_daily_query(
            ["F12", "F23", "F24"],
            volume_to_shares=1.0,
            notional_to_cny=1.0,
        )

        rows = con.execute(sql).fetchall()
        result = {row[0]: row[2:] for row in rows}

        assert math.isclose(result[1][0], math.log(1.1))
        assert math.isclose(result[1][1], math.log1p(1000))
        assert math.isclose(result[1][2], math.log1p(10000))

        print("PASS: Exact F12, F23, F24")

        assert result[2][0] is None
        print("PASS: Inconsistent VWAP rejected")

        assert result[3] == (None, 0.0, 0.0)
        print("PASS: Zero trading activity")

    finally:
        con.close()


if __name__ == "__main__":
    test_unit_features()