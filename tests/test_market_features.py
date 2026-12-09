import math

import duckdb
import numpy as np

from eif.features.market import (
    MARKET_FEATURE_IDS,
    BENCHMARK_FEATURE_IDS,
    build_market_query,
    build_benchmark_query,
)


# ==================================================
# 1. Shared numerical validation utilities
# ==================================================

def assert_close(actual, expected, context=None):

    if expected is None:

        assert actual is None, (
            context, actual, expected
        )

    else:

        assert actual is not None, (
            context, actual, expected
        )

        assert math.isclose(
            actual,
            expected,
            rel_tol=1e-9,
            abs_tol=1e-10,
        ), (context, actual, expected)


def fetch_panel(con, sql, params, feature_ids):

    rows = con.execute(sql, params).fetchall()

    result = {}

    for date, stock, *features in rows:

        assert len(features) == len(feature_ids)

        key = (date, stock)

        assert key not in result, (
            "Duplicate stock-date key", key
        )

        result[key] = dict(
            zip(feature_ids, features)
        )

    return result


# ==================================================
# 2. Cross-sectional market features
#    F49-F51, F53-F56, F63
# ==================================================

def test_synthetic():

    con = duckdb.connect(":memory:")

    try:

        con.execute("""
            CREATE TABLE equity_price_history (
                date INTEGER,
                wind_code VARCHAR,
                session_idx INTEGER,
                segment_id BIGINT,
                close_adj DOUBLE,
                log_return DOUBLE,
                overnight_return DOUBLE,
                notional DOUBLE,
                spread_mean DOUBLE,
                spread_coverage_seconds DOUBLE
            )
        """)

        rows = []
        histories = {}
        notionals = {}

        # A and B: identical upward momentum
        # C: downward momentum
        # D: insufficient historical observations

        for stock in ["A", "B", "C", "D"]:

            history = []
            amounts = []

            for t in range(1, 23):

                if stock == "D" and t < 22:
                    continue

                if stock in ["A", "B"]:

                    price = 100.0 + t

                elif stock == "C":

                    price = 150.0 - t

                else:

                    price = 100.0

                notional = {
                    "A": 1_000_000.0,
                    "B": 2_000_000.0,
                    "C": 3_000_000.0,
                    "D": 1_000_000.0,
                }[stock]

                spread = {
                    "A": 0.01,
                    "B": 0.02,
                    "C": 0.03,
                    "D": None,
                }[stock]

                # B and D have invalid spread coverage
                coverage = (
                    0.0 if stock in ["B", "D"]
                    else 10000.0
                )

                history.append(price)
                amounts.append(notional)

                r = (
                    math.log(history[-1])
                    - math.log(history[-2])
                    if len(history) >= 2
                    else None
                )

                g = 0.5 * r if r is not None else None

                rows.append((
                    t,
                    stock,
                    t,
                    1,
                    price,
                    r,
                    g,
                    notional,
                    spread,
                    coverage,
                ))

            histories[stock] = np.array(history)
            notionals[stock] = np.array(amounts)

        con.executemany("""
            INSERT INTO equity_price_history
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, rows)

        def query(date=None, wind_code=None):

            sql, params = build_market_query(
                date=date,
                wind_code=wind_code,
                notional_to_cny=1.0,
            )

            return fetch_panel(
                con,
                sql,
                params,
                MARKET_FEATURE_IDS,
            )

        full = query()

        assert len(full) == len(rows)

        print("PASS: Unique stock-date keys")

        # ==========================================
        # Independent NumPy references
        # ==========================================

        returns = np.array([
            np.log(
                histories[s][-1]
                / histories[s][-2]
            )
            for s in ["A", "B", "C"]
        ])

        amihud_values = []

        for stock in ["A", "B", "C"]:

            r = np.diff(
                np.log(histories[stock])
            )

            a = notionals[stock][-20:]

            amihud = np.mean(
                np.abs(np.expm1(r[-20:]))
                / (a / 1_000_000.0)
            )

            amihud_values.append(amihud)

        expected = {
            "F49": 2 / 3,
            "F50": 2 / 3,
            "F51": 2 / 3,
            "F53": np.mean(returns),
            "F54": np.std(returns, ddof=1),
            "F55": 0.02,
            "F56": np.median(amihud_values),
        }

        # ==========================================
        # Test 1: Common market features
        # ==========================================

        for stock in ["A", "B", "C", "D"]:

            actual = full[(22, stock)]

            for fid, target in expected.items():

                assert_close(
                    actual[fid],
                    target,
                    context=(stock, fid),
                )

        print("PASS: Market features match NumPy")
        print("PASS: Common market values")
        print("PASS: Feature-specific valid populations")
        print("PASS: Invalid spread coverage excluded")

        # ==========================================
        # Test 2: Momentum ranking and ties
        # ==========================================

        assert_close(full[(22, "C")]["F63"], 0.0)
        assert_close(full[(22, "A")]["F63"], 0.75)
        assert_close(full[(22, "B")]["F63"], 0.75)
        assert_close(full[(22, "D")]["F63"], None)

        print("PASS: Momentum ranking with average ties")

        # ==========================================
        # Test 3: Insufficient history
        # ==========================================

        for fid in [
            "F49", "F50", "F51",
            "F53", "F54", "F56", "F63",
        ]:

            assert full[(1, "A")][fid] is None

        assert full[(20, "A")]["F63"] is None
        assert full[(20, "A")]["F56"] is None

        print("PASS: Insufficient history")

        # ==========================================
        # Test 4: Output filtering
        # ==========================================

        filtered = query(
            date=22,
            wind_code="A",
        )

        assert len(filtered) == 1

        for fid in MARKET_FEATURE_IDS:

            assert_close(
                filtered[(22, "A")][fid],
                full[(22, "A")][fid],
                context=fid,
            )

        print("PASS: Cross-sectional context preserved")

        # ==========================================
        # Test 5: Singleton market and causality
        # ==========================================

        r = math.log(123.0 / 122.0)

        con.execute("""
            INSERT INTO equity_price_history
            VALUES (
                23, 'A', 23, 1,
                123.0, ?, ?,
                1000000.0, 0.01, 10000.0
            )
        """, [r, 0.5 * r])

        updated = query()

        assert updated[(23, "A")]["F63"] is None
        assert updated[(23, "A")]["F54"] is None

        for key in full:

            for fid in MARKET_FEATURE_IDS:

                assert_close(
                    updated[key][fid],
                    full[key][fid],
                    context=(key, fid),
                )

        print("PASS: Singleton market handling")
        print("PASS: No future-data leakage")

        print("\nAll market feature tests passed.")

    finally:

        con.close()


# ==================================================
# 3. CSI 300 benchmark features
#    F45-F48, F57-F60
# ==================================================

def test_benchmark():

    con = duckdb.connect(":memory:")

    try:

        # ==========================================
        # Synthetic benchmark history
        # ==========================================

        # 100 prices and 99 daily returns

        t = np.arange(1, 100)

        r_m = (
            0.001
            + 0.01 * np.sin(t / 3.0)
        )

        prices = 1000.0 * np.exp(
            np.r_[0.0, np.cumsum(r_m)]
        )

        con.execute("""
            CREATE TABLE benchmark_daily (
                date INTEGER,
                index_close DOUBLE
            )
        """)

        con.executemany("""
            INSERT INTO benchmark_daily
            VALUES (?, ?)
        """, [
            (d, float(p))
            for d, p in enumerate(prices, start=1)
        ])

        # EIF starts on session 26.
        # Sessions 1-25 provide benchmark warm-up.

        con.execute("""
            CREATE TABLE daily_primitives AS

            SELECT range::INTEGER AS date

            FROM range(26, 101)
        """)

        # ==========================================
        # Synthetic stock return histories
        # ==========================================

        con.execute("""
            CREATE TABLE equity_price_history (
                date INTEGER,
                wind_code VARCHAR,
                segment_id INTEGER,
                log_return DOUBLE
            )
        """)

        # Stock A: systematic + idiosyncratic returns

        r_a = (
            0.0005
            + 1.5 * r_m
            + 0.003 * np.cos(t / 2.0)
        )

        # Stock B: constant returns

        r_b = np.zeros_like(r_m)

        for stock, returns in [
            ("A", r_a),
            ("B", r_b),
        ]:

            # First observation has no valid stock return

            rows = [
                (26, stock, 1, None)
            ]

            rows.extend([
                (
                    d,
                    stock,
                    1,
                    float(returns[d - 2]),
                )
                for d in range(27, 101)
            ])

            con.executemany("""
                INSERT INTO equity_price_history
                VALUES (?, ?, ?, ?)
            """, rows)

        def query(date=100, wind_code="A"):

            sql, params = build_benchmark_query(
                date=date,
                wind_code=wind_code,
            )

            panel = fetch_panel(
                con,
                sql,
                params,
                BENCHMARK_FEATURE_IDS,
            )

            assert len(panel) == 1

            return panel[(date, wind_code)]

        # ==========================================
        # Test 1: Independent NumPy OLS regression
        # ==========================================

        x = r_m[-60:]
        y = r_a[-60:]

        X = np.column_stack([
            np.ones(60),
            x,
        ])

        alpha, beta = np.linalg.lstsq(
            X,
            y,
            rcond=None,
        )[0]

        residual = y - alpha - beta * x

        expected = {
            "F45": r_m[-1],

            "F46": r_m[-5:].sum(),

            "F47": r_m[-20:].sum(),

            "F48": np.std(
                r_m[-20:], ddof=1
            ),

            "F57": r_a[-1] - r_m[-1],

            "F58": (
                r_a[-20:] - r_m[-20:]
            ).sum(),

            "F59": beta,

            "F60": np.std(
                residual, ddof=1
            ),
        }

        actual = query()

        assert set(actual) == set(expected)

        for fid, target in expected.items():

            assert_close(
                actual[fid],
                target,
                context=fid,
            )

        print("PASS: All 8 benchmark features match NumPy")

        # ==========================================
        # Test 2: Benchmark historical warm-up
        # ==========================================

        first = query(date=26)

        assert_close(
            first["F45"],
            r_m[24],
        )

        assert_close(
            first["F46"],
            r_m[20:25].sum(),
        )

        assert_close(
            first["F47"],
            r_m[5:25].sum(),
        )

        assert_close(
            first["F48"],
            np.std(r_m[5:25], ddof=1),
        )

        for fid in ["F57", "F58", "F59", "F60"]:

            assert first[fid] is None

        print("PASS: Historical benchmark warm-up")

        # ==========================================
        # Test 3: Constant stock returns
        # ==========================================

        constant = query(wind_code="B")

        assert_close(constant["F59"], 0.0)
        assert_close(constant["F60"], 0.0)

        print("PASS: Constant stock returns")

        # ==========================================
        # Test 4: Complete rolling windows
        # ==========================================

        assert query(date=45)["F58"] is None
        assert query(date=46)["F58"] is not None

        assert query(date=85)["F59"] is None
        assert query(date=86)["F59"] is not None

        assert query(date=85)["F60"] is None
        assert query(date=86)["F60"] is not None

        print("PASS: Complete rolling windows")

        # ==========================================
        # Test 5: Output filtering
        # ==========================================

        sql, params = build_benchmark_query()

        full = fetch_panel(
            con,
            sql,
            params,
            BENCHMARK_FEATURE_IDS,
        )

        # 75 sessions per stock, two stocks

        assert len(full) == 150

        for fid in BENCHMARK_FEATURE_IDS:

            assert_close(
                full[(100, "A")][fid],
                actual[fid],
                context=fid,
            )

        print("PASS: Unique stock-date keys")
        print("PASS: Output filtering")

        # ==========================================
        # Test 6: No future-data leakage
        # ==========================================

        before = query(date=90)

        con.execute("""
            UPDATE benchmark_daily
            SET index_close = index_close * 1.1
            WHERE date = 100
        """)

        after = query(date=90)

        for fid in BENCHMARK_FEATURE_IDS:

            assert_close(
                after[fid],
                before[fid],
                context=fid,
            )

        # Restore original benchmark price

        con.execute("""
            UPDATE benchmark_daily
            SET index_close = ?
            WHERE date = 100
        """, [float(prices[-1])])

        print("PASS: No future-data leakage")

        # ==========================================
        # Test 7: Missing stock return
        # ==========================================

        con.execute("""
            UPDATE equity_price_history
            SET log_return = NULL
            WHERE date = 95
              AND wind_code = 'A'
        """)

        missing_stock = query()

        for fid in ["F58", "F59", "F60"]:

            assert missing_stock[fid] is None

        for fid in ["F45", "F46", "F47", "F48"]:

            assert_close(
                missing_stock[fid],
                actual[fid],
                context=fid,
            )

        # Restore original stock return

        con.execute("""
            UPDATE equity_price_history
            SET log_return = ?
            WHERE date = 95
              AND wind_code = 'A'
        """, [float(r_a[93])])

        print("PASS: Missing stock observations")

        # ==========================================
        # Test 8: Missing benchmark session
        # ==========================================

        con.execute("""
            DELETE FROM benchmark_daily
            WHERE date = 95
        """)

        # Missing price invalidates two daily returns

        assert query(date=95)["F45"] is None
        assert query(date=96)["F45"] is None

        missing_market = query()

        for fid in [
            "F46", "F47", "F48",
            "F58", "F59", "F60",
        ]:

            assert missing_market[fid] is None

        # Restore original benchmark observation

        con.execute("""
            INSERT INTO benchmark_daily
            VALUES (95, ?)
        """, [float(prices[94])])

        print("PASS: Missing benchmark sessions")

        # ==========================================
        # Test 9: Stock segment isolation
        # ==========================================

        con.execute("""
            UPDATE equity_price_history
            SET segment_id = 2
            WHERE wind_code = 'A'
              AND date >= 90
        """)

        con.execute("""
            UPDATE equity_price_history
            SET log_return = NULL
            WHERE wind_code = 'A'
              AND date = 90
        """)

        isolated = query()

        for fid in ["F58", "F59", "F60"]:

            assert isolated[fid] is None

        assert isolated["F57"] is not None

        for fid in ["F45", "F46", "F47", "F48"]:

            assert_close(
                isolated[fid],
                actual[fid],
                context=fid,
            )

        # Restore original stock segment

        con.execute("""
            UPDATE equity_price_history
            SET segment_id = 1
            WHERE wind_code = 'A'
        """)

        con.execute("""
            UPDATE equity_price_history
            SET log_return = ?
            WHERE wind_code = 'A'
              AND date = 90
        """, [float(r_a[88])])

        print("PASS: Stock segment isolation")

        # ==========================================
        # Test 10: Zero benchmark variance
        # ==========================================

        con.execute("""
            UPDATE benchmark_daily
            SET index_close = 1000.0
        """)

        constant_market = query()

        assert_close(
            constant_market["F48"],
            0.0,
        )

        assert constant_market["F59"] is None
        assert constant_market["F60"] is None

        print("PASS: Zero benchmark variance")

        print("\nAll benchmark feature tests passed.")

    finally:

        con.close()


# ==================================================
# 4. Main test entry point
# ==================================================

if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("CROSS-SECTIONAL MARKET FEATURE TESTS")
    print("=" * 60)

    test_synthetic()

    print("\n" + "=" * 60)
    print("CSI 300 BENCHMARK FEATURE TESTS")
    print("=" * 60)

    test_benchmark()

    print("\n" + "=" * 60)
    print("ALL MARKET FEATURE TESTS PASSED")
    print(
        f"Total validated features: "
        f"{len(MARKET_FEATURE_IDS) + len(BENCHMARK_FEATURE_IDS)}"
    )
    print("=" * 60)