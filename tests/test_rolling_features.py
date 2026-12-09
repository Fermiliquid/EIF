
from pathlib import Path
import math

import duckdb

from eif.catalog import DataCatalog

from eif.features.rolling import (
    build_rolling_query,
)


ROOT = Path(__file__).resolve().parents[1]


# Set to 1.0 ONLY if depth5_mean and notional
# are confirmed to use the same monetary units.
#
# Leave as None until the units are validated.

DEPTH_TO_NOTIONAL_SCALE = None


# ==================================================
# 1. Synthetic mathematical validation
# ==================================================

def test_synthetic():

    print("=== SYNTHETIC TEST ===")

    con = duckdb.connect(":memory:")

    try:

        # Artificial trading sessions 1-22.
        #
        # Company A: complete history
        # Company B: missing session 5
        # Company C: zero trading activity

        con.execute("""

            CREATE TABLE daily_primitives AS

            SELECT
                k AS date,
                wind_code,

                CASE
                    WHEN wind_code = 'C' THEN 0.0
                    ELSE CAST(k AS DOUBLE)
                END AS volume,

                CASE
                    WHEN wind_code = 'C' THEN 0.0
                    ELSE 100.0 * k
                END AS notional,

                CASE
                    WHEN wind_code = 'C' THEN 0.0
                    ELSE 50.0 * k
                END AS depth5_mean

            FROM range(1, 23) AS r(k)

            CROSS JOIN (
                VALUES ('A'), ('B'), ('C')
            ) AS s(wind_code)

            WHERE NOT (
                wind_code = 'B'
                AND k = 5
            )

        """)

        sql, params = build_rolling_query(
            feature_ids=["F26", "F27", "F33"],
            depth_to_notional_scale=1.0,
        )

        rows = con.execute(
            sql,
            params,
        ).fetchall()

        # Convert results into a dictionary
        # indexed by (company, date).

        results = {
            (wind_code, date): (f26, f27, f33)

            for date, wind_code, f26, f27, f33
            in rows
        }

        # ------------------------------------------
        # Test 1: Insufficient history
        # ------------------------------------------

        assert results[("A", 19)][0] is None
        assert results[("A", 19)][1] is None
        assert results[("A", 20)][2] is None

        print("PASS: Insufficient history")

        # ------------------------------------------
        # Test 2: Exact F26 and F27
        # ------------------------------------------

        expected = 20.0 / 10.5

        f26, f27, _ = results[("A", 20)]

        assert math.isclose(
            f26,
            expected,
            rel_tol=1e-10,
        )

        assert math.isclose(
            f27,
            expected,
            rel_tol=1e-10,
        )

        print("PASS: F26 and F27 exact values")

        # ------------------------------------------
        # Test 3: F33 lagged denominator
        # ------------------------------------------

        _, _, f33 = results[("A", 21)]

        assert math.isclose(
            f33,
            1.0,
            rel_tol=1e-10,
        )

        print("PASS: F33 lagged window")

        # ------------------------------------------
        # Test 4: Missing market session
        # ------------------------------------------

        assert results[("B", 20)][0] is None
        assert results[("B", 20)][1] is None
        assert results[("B", 21)][2] is None

        print("PASS: Missing trading session")

        # ------------------------------------------
        # Test 5: Zero denominator
        # ------------------------------------------

        assert results[("C", 21)] == (
            None, None, None
        )

        print("PASS: Zero denominator")

        # ------------------------------------------
        # Test 6: Output filtering
        # ------------------------------------------

        sql, params = build_rolling_query(
            feature_ids=["F26", "F27", "F33"],
            date=21,
            wind_code="A",
            depth_to_notional_scale=1.0,
        )

        result = con.execute(
            sql,
            params,
        ).fetchone()

        assert result is not None
        assert result[0] == 21
        assert result[1] == "A"

        assert math.isclose(
            result[4],
            1.0,
            rel_tol=1e-10,
        )

        print("PASS: Output filtering")

        print("\nAll synthetic tests passed.")

    finally:
        con.close()


# ==================================================
# 2. Real historical data validation
# ==================================================

def test_real_data():

    print("\n=== REAL DATA TEST ===")

    catalog = DataCatalog(ROOT)

    try:

        catalog.register()
        con = catalog.con

        # ------------------------------------------
        # Check uniqueness of stock-date records
        # ------------------------------------------

        duplicate = con.execute("""

            SELECT
                date,
                wind_code,
                COUNT(*) AS n

            FROM daily_primitives

            GROUP BY date, wind_code

            HAVING COUNT(*) > 1

            LIMIT 1

        """).fetchone()

        assert duplicate is None, (
            f"Duplicate stock-date key: {duplicate}"
        )

        print("PASS: Unique stock-date keys")

        # ------------------------------------------
        # Select a date with sufficient history
        # ------------------------------------------

        dates = con.execute("""

            SELECT DISTINCT date
            FROM daily_primitives
            ORDER BY date
            LIMIT 21

        """).fetchall()

        if len(dates) < 21:
            raise ValueError(
                "At least 21 trading sessions required"
            )

        test_date = dates[-1][0]

        print(f"Test date: {test_date}")

        # ------------------------------------------
        # Select available rolling features
        # ------------------------------------------

        feature_ids = [
            "F26",
            "F27",
        ]

        if DEPTH_TO_NOTIONAL_SCALE is not None:

            feature_ids.append("F33")

        else:

            print(
                "F33 skipped: monetary units "
                "not yet validated"
            )

        # ------------------------------------------
        # Generate and execute SQL
        # ------------------------------------------

        sql, params = build_rolling_query(
            feature_ids=feature_ids,
            date=test_date,
            depth_to_notional_scale=(
                DEPTH_TO_NOTIONAL_SCALE
            ),
        )

        df = con.execute(
            sql,
            params,
        ).df()

        print("\n=== RESULT ===")
        print(f"Rows: {len(df)}")
        print(f"Columns: {len(df.columns)}")

        print(
            df.head(10).to_string(index=False)
        )

        # ------------------------------------------
        # Validate output structure
        # ------------------------------------------

        assert len(df) > 0

        assert not df.duplicated(
            ["date", "wind_code"]
        ).any()

        # ------------------------------------------
        # Validate mathematical bounds
        # ------------------------------------------

        for feature_id in ["F26", "F27"]:

            valid = df[feature_id].dropna()

            assert len(valid) > 0

            assert valid.between(
                0.0,
                20.0 + 1e-10,
            ).all()

        if "F33" in feature_ids:

            valid = df["F33"].dropna()

            assert len(valid) > 0
            assert (valid >= 0).all()

        print("\nPASS: Mathematical bounds")

        # ------------------------------------------
        # Inspect feature availability
        # ------------------------------------------

        coverage = (
            df[feature_ids]
            .notna()
            .mean()
        )

        print("\n=== FEATURE COVERAGE ===")
        print(coverage.to_string())

        print("\nAll real-data tests passed.")

    finally:
        catalog.close()


# ==================================================
# 3. Main entry point
# ==================================================

def main():

    test_synthetic()
    test_real_data()


if __name__ == "__main__":
    main()
