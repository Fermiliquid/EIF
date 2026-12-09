import math

import duckdb
import numpy as np

from eif.features.rolling import build_price_rolling_query


FEATURE_IDS = [
    "F06",
    "F08",
    "F09",
    "F10",
    "F11",
    "F14",
    "F15",
    "F18",
    "F20",
    "F21",
    "F22",
    "F35",
]

NOTIONAL_TO_CNY = 1.0


# ==================================================
# 1. Independent NumPy reference implementation
# ==================================================

def reference_features(prices, notionals):

    p = np.asarray(prices, dtype=float)
    a = np.asarray(notionals, dtype=float)

    r = np.diff(np.log(p))
    g = 0.5 * r

    result = dict.fromkeys(FEATURE_IDS, None)

    # F06: Price efficiency ratio
    if len(p) >= 21:

        window = p[-21:]
        path = np.abs(np.diff(window)).sum()

        if path > 0:
            result["F06"] = (
                abs(window[-1] - window[0]) / path
            )

    # F08, F09, F10: Momentum
    for fid, n in [
        ("F08", 5),
        ("F09", 20),
        ("F10", 60),
    ]:

        if len(p) >= n + 1:
            result[fid] = np.log(p[-1] / p[-n-1])

    # F11: Moving-average deviation
    if len(p) >= 20:

        result["F11"] = np.log(
            p[-1] / p[-20:].mean()
        )

    # F14: 5-day return volatility
    if len(r) >= 5:

        result["F14"] = np.std(r[-5:], ddof=1)

    # F15 and F18: 20-day volatility
    if len(r) >= 20:

        result["F15"] = np.std(r[-20:], ddof=1)
        result["F18"] = np.std(g[-20:], ddof=1)

    # F20: 60-day return skewness
    if len(r) >= 60:

        z = r[-60:] - r[-60:].mean()
        m2 = np.mean(z**2)

        if m2 > 0:
            result["F20"] = (
                np.mean(z**3) / m2**1.5
            )

    # F21: Maximum drawdown
    if len(p) >= 20:

        window = p[-20:]
        peak = np.maximum.accumulate(window)

        result["F21"] = np.min(
            np.log(window / peak)
        )

    # F22: Lag-one return autocorrelation
    if len(r) >= 20:

        x = r[-20:-1]
        y = r[-19:]

        if np.ptp(x) > 0 and np.ptp(y) > 0:

            result["F22"] = np.corrcoef(x, y)[0, 1]

    # F35: Amihud illiquidity
    if len(r) >= 20:

        simple_returns = np.expm1(r[-20:])
        notional_million = a[-20:] / 1_000_000.0

        if np.all(notional_million > 0):

            result["F35"] = np.mean(
                np.abs(simple_returns)
                / notional_million
            )

    return [result[fid] for fid in FEATURE_IDS]


# ==================================================
# 2. Utility for numerical comparison
# ==================================================

def assert_features(actual, expected, context):

    assert len(actual) == len(expected) == len(FEATURE_IDS)

    for fid, value, target in zip(
        FEATURE_IDS, actual, expected
    ):

        if target is None:

            assert value is None, (
                context, fid, value, target
            )

        else:

            assert value is not None, (
                context, fid, value, target
            )

            assert math.isclose(
                value,
                target,
                rel_tol=1e-10,
                abs_tol=1e-10,
            ), (context, fid, value, target)


# ==================================================
# 3. Synthetic mathematical validation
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
                notional DOUBLE
            )
        """)

        rows = []
        expected = {}

        # A: Trending prices
        # B: Constant prices
        # C: Oscillating prices with missing session

        for stock in ["A", "B", "C"]:

            segment = 1
            history = []
            notionals = []

            for t in range(1, 81):

                # Simulate a missing trading session
                if stock == "C" and t == 30:
                    continue

                # Start a new price-history segment
                if stock == "C" and t == 31:

                    segment += 1
                    history = []
                    notionals = []

                # Construct synthetic adjusted prices
                if stock == "A":

                    price = 100.0 + t

                elif stock == "B":

                    price = 100.0

                else:

                    price = 100.0 + t + 5 * (-1)**t

                # Vary daily notional between
                # 1 million and 3 million CNY
                notional = (
                    1_000_000.0 * (1 + t % 3)
                )

                history.append(price)
                notionals.append(notional)

                # Calculate daily log return
                r = (
                    math.log(history[-1])
                    - math.log(history[-2])
                    if len(history) >= 2
                    else None
                )

                # Synthetic overnight return
                g = 0.5 * r if r is not None else None

                rows.append((
                    t,
                    stock,
                    t,
                    segment,
                    price,
                    r,
                    g,
                    notional,
                ))

                expected[(t, stock)] = (
                    reference_features(
                        history,
                        notionals,
                    )
                )

        con.executemany("""
            INSERT INTO equity_price_history
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, rows)

        # ------------------------------------------
        # Test 1: All rolling features against NumPy
        # ------------------------------------------

        sql, params = build_price_rolling_query(
            feature_ids=FEATURE_IDS,
            notional_to_cny=NOTIONAL_TO_CNY,
        )

        results = con.execute(sql, params).fetchall()

        assert len(results) == len(rows)

        assert len({
            (row[0], row[1])
            for row in results
        }) == len(rows)

        for date, stock, *features in results:

            assert_features(
                actual=features,
                expected=expected[(date, stock)],
                context=(date, stock),
            )

        print(
            f"PASS: All {len(FEATURE_IDS)} "
            "features match NumPy"
        )

        print("PASS: Unique stock-date keys")
        print("PASS: Constant and trending prices")
        print("PASS: Insufficient history")
        print("PASS: Segment isolation")

        # ------------------------------------------
        # Test 2: Output filtering
        # ------------------------------------------

        sql, params = build_price_rolling_query(
            feature_ids=FEATURE_IDS,
            date=80,
            wind_code="A",
            notional_to_cny=NOTIONAL_TO_CNY,
        )

        result = con.execute(sql, params).fetchall()

        assert len(result) == 1
        assert result[0][:2] == (80, "A")

        assert_features(
            actual=result[0][2:],
            expected=expected[(80, "A")],
            context=(80, "A"),
        )

        print("PASS: Output filtering")

        # ------------------------------------------
        # Test 3: F35 conversion factor
        # ------------------------------------------

        sql, params = build_price_rolling_query(
            feature_ids=["F35"],
            date=80,
            wind_code="A",
            notional_to_cny=2.0,
        )

        actual = con.execute(
            sql, params
        ).fetchone()[2]

        original = expected[(80, "A")][
            FEATURE_IDS.index("F35")
        ]

        # Doubling the monetary scale should
        # halve the Amihud illiquidity ratio.
        assert math.isclose(
            actual,
            original / 2.0,
            rel_tol=1e-10,
        )

        print("PASS: F35 notional conversion factor")

        # ------------------------------------------
        # Test 4: F35 zero-notional handling
        # ------------------------------------------

        con.execute("""
            UPDATE equity_price_history
            SET notional = 0
            WHERE wind_code = 'A'
              AND date = 80
        """)

        sql, params = build_price_rolling_query(
            feature_ids=["F35"],
            date=80,
            wind_code="A",
            notional_to_cny=NOTIONAL_TO_CNY,
        )

        result = con.execute(sql, params).fetchone()

        assert result[2] is None

        print("PASS: F35 zero-notional handling")

        # ------------------------------------------
        # Test 5: F35 missing-notional handling
        # ------------------------------------------

        con.execute("""
            UPDATE equity_price_history
            SET notional = NULL
            WHERE wind_code = 'A'
              AND date = 80
        """)

        result = con.execute(sql, params).fetchone()

        assert result[2] is None

        print("PASS: F35 missing-notional handling")

        print("\nAll rolling price feature tests passed.")

    finally:

        con.close()


if __name__ == "__main__":

    test_synthetic()