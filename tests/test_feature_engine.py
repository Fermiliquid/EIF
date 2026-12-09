"""Integration tests for FeatureEngine.

Run from the EIF root:
    PYTHONPATH=src python tests/test_feature_engine.py
    PYTHONPATH=src python tests/test_feature_engine.py --real
    PYTHONPATH=src python -m pytest tests/test_feature_engine.py -q
"""
import argparse
from pathlib import Path
import math
import warnings

import duckdb
import numpy as np
import pandas as pd

from eif.catalog import DataCatalog
from eif.engine import FeatureEngine, ACTIVE_FEATURE_IDS, DEFERRED_FEATURE_IDS
from eif.features.daily import build_daily_query
from eif.features.rolling import build_rolling_query, build_price_rolling_query
from eif.features.intraday import build_f36_query
from eif.features.distribution import build_f37_query, get_prior_sessions
from eif.features.market import build_market_query, build_benchmark_query
from eif.universe import register_equity_view
from eif.price_history import register_price_history

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["date", "wind_code"]
A, B, C, D, ETF = "600001.SH", "000001.SZ", "600002.SH", "000002.SZ", "510300.SH"
EXPECTED_IDS = [f"F{i:02d}" for i in range(1, 65) if i not in {25, 30, 33, 52, 61, 62, 64}]
COMMON = ["F45", "F46", "F47", "F48", "F49", "F50", "F51", "F53", "F54", "F55", "F56"]


def assert_raises(exc, fn):
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"Expected {exc.__name__}")


def assert_equal(left, right):
    pd.testing.assert_frame_equal(
        left.sort_values(KEYS).reset_index(drop=True),
        right.sort_values(KEYS).reset_index(drop=True),
        check_dtype=False, check_exact=False, rtol=1e-7, atol=1e-10,
    )


def make_fixture():
    """78 sessions, three established equities, a recent IPO and an ETF.

    Includes an ex-reference price jump, a missing session, a zero-volume
    observation, a missing distribution, and absent intraday recovery events.
    """
    con = duckdb.connect(":memory:")
    con.execute("SET threads = 2")
    all_dates = [int(x.strftime("%Y%m%d")) for x in pd.bdate_range("2025-01-02", periods=90)]
    days = all_dates[12:]
    daily, intraday, spreads, benchmark = [], [], [], []
    bm = 3000.0
    for j, date in enumerate(all_dates):
        bm *= math.exp(0.001 + 0.005 * math.sin(j * 0.77))
        benchmark.append((date, bm))
    for code, drift in [(A, .003), (B, -.002), (C, .001), (D, .006), (ETF, .08)]:
        last = 20.0
        for j, date in enumerate(days):
            r = drift + .004 * math.sin(j * .51 + len(code) + drift * 10)
            ref = last / 2 if code == A and j == 45 else last
            close = ref * math.exp(r)
            opening = ref * math.exp(r * .25)
            last = close
            if (code == D and j < 73) or (code == C and j == 40):
                continue
            volume = 1000.0 + j * 15
            if code == C and j == 42:
                volume = 0.0
            amount = volume * (opening + close) / 2
            daily.append(dict(
                date=date, wind_code=code, open=opening, high=max(opening, close)*1.005,
                low=min(opening, close)*.995, close=close, prev_close=ref,
                volume=volume, notional=amount, close30_notional=amount*.2,
                direction_notional=amount*.25, direction_total_notional=amount,
                rv_5m=.0004, downside_rv_5m=.0001, valid_return_intervals=47,
                spread_mean=.01 if code != ETF else .8, spread_p90=.02,
                spread_coverage_seconds=100.0, depth5_mean=100.0,
                depth5_mean_sq=12500.0, imbalance1_mean=.1,
                imbalance5_mean=.2, imbalance5_autocorr=.3,
                close30_positive_imbalance=.4, top_concentration_mean=.5,
                slope_asymmetry_mean=-.1, microprice_deviation_mean=.0005,
            ))
            if code != D:
                depths = [100., 60., 90.] if code == A else [100., 100., 100.]
                intraday.extend((date, code, 1, k, v, 0.0) for k, v in enumerate(depths))
            if code == C and j == 72:
                continue
            dist = [(0.01, 75.), (0.02, 25.)] if j < 75 else [(0.01, 50.), (.03, 50.)]
            spreads.extend((date, code, spread, weight) for spread, weight in dist)
    fixtures = {
        "daily_primitives": pd.DataFrame(daily),
        "intraday_5min": pd.DataFrame(intraday, columns=[*KEYS, "session_id", "bar_id", "depth5", "depth_age_seconds"]),
        "spread_distribution": pd.DataFrame(spreads, columns=[*KEYS, "spread", "observed_seconds"]),
        "benchmark_daily": pd.DataFrame(benchmark, columns=["date", "index_close"]),
    }
    for name, frame in fixtures.items():
        con.register("fixture_frame", frame)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM fixture_frame")
        con.unregister("fixture_frame")
    return con, days


def direct_panel(con, date, engine, wind_code=None):
    """Independent orchestration: existing builders, unbounded history.

    This checks routing, parameter ordering, bounded-window equivalence and
    joins; it does not replace the original feature-level mathematical tests.
    """
    register_equity_view(con)
    register_price_history(con)
    base = con.execute("SELECT date, wind_code FROM equity_daily_primitives WHERE date = ?", [date]).df()
    if wind_code is not None:
        base = base.loc[base.wind_code == wind_code]
    routes = {
        "daily": lambda f: (build_daily_query(f, filter_by_date=True, **engine.daily_options), [date]),
        "activity": lambda f: build_rolling_query(f, date=date, wind_code=wind_code),
        "price_rolling": lambda f: build_price_rolling_query(f, date=date, wind_code=wind_code,
                                                            notional_to_cny=engine.notional_to_cny),
        "intraday": lambda f: build_f36_query(date=date, wind_code=wind_code),
        "distribution": lambda f: build_f37_query(date, get_prior_sessions(con, date), wind_code=wind_code),
        "market": lambda f: build_market_query(f, date=date, wind_code=wind_code,
                                               notional_to_cny=engine.notional_to_cny),
        "benchmark": lambda f: build_benchmark_query(f, date=date, wind_code=wind_code),
    }
    for name, builder in routes.items():
        fids = [fid for fid in EXPECTED_IDS if fid in engine.groups[name]]
        sql, params = builder(fids)
        right = con.execute(sql, params).df()
        if wind_code is not None:
            right = right.loc[right.wind_code == wind_code]
        right = right.replace([np.inf, -np.inf], np.nan)
        base = base.merge(right, on=KEYS, how="left", validate="one_to_one")
    return base[[*KEYS, *EXPECTED_IDS]]


def check_panel(con, panel, dates):
    assert list(panel.columns) == [*KEYS, *EXPECTED_IDS]
    assert not panel.duplicated(KEYS).any()
    assert not panel[KEYS].isna().any().any()
    assert set(panel.date) == set(dates)
    assert not np.isinf(panel[EXPECTED_IDS].to_numpy(dtype=float)).any()
    expected = con.execute("""
        SELECT date, wind_code FROM equity_daily_primitives
        WHERE date IN (SELECT UNNEST(CAST(? AS INTEGER[]))) ORDER BY date, wind_code
    """, [list(dates)]).df()
    assert_equal(panel[KEYS], expected)
    # Cross-sectional values must be common across all eligible stocks.
    for fid in COMMON:
        assert panel.groupby("date")[fid].nunique(dropna=False).le(1).all(), fid
    for fid in ["F06", "F19", "F28", "F37", "F41", "F42", "F49", "F50", "F51", "F63"]:
        assert panel[fid].dropna().between(-1e-8, 1+1e-8).all(), fid
    for fid in ["F07", "F29", "F38", "F39", "F40", "F43"]:
        assert panel[fid].dropna().between(-1-1e-8, 1+1e-8).all(), fid
    for fid in ["F13", "F14", "F15", "F16", "F17", "F18", "F23", "F24", "F26", "F27",
                "F31", "F32", "F34", "F35", "F36", "F48", "F54", "F55", "F56", "F60"]:
        assert (panel[fid].dropna() >= -1e-8).all(), fid
    assert (panel.F21.dropna() <= 1e-8).all()
    valid = panel[["F01", "F04", "F05"]].dropna()
    np.testing.assert_allclose(valid.F04, valid.F01 + valid.F05, rtol=1e-7, atol=1e-10)
    valid = panel[["F04", "F45", "F57"]].dropna()
    np.testing.assert_allclose(valid.F57, valid.F04 - valid.F45, rtol=1e-7, atol=1e-10)
    valid = panel[["F09", "F47", "F58"]].dropna()
    np.testing.assert_allclose(valid.F58, valid.F09 - valid.F47, rtol=1e-7, atol=1e-10)
    for _, day in panel.groupby("date"):
        r = day.F04.dropna()
        if len(r):
            np.testing.assert_allclose(day.F49, (r > 0).mean(), atol=1e-10)
            np.testing.assert_allclose(day.F53, r.mean(), atol=1e-10)
        if len(r) > 1:
            np.testing.assert_allclose(day.F54, r.std(ddof=1), atol=1e-10)
        mom = day.F09.dropna()
        if len(mom) > 1:
            rank = (mom.rank(method="average") - 1) / (len(mom)-1)
            np.testing.assert_allclose(day.loc[mom.index, "F63"], rank, atol=1e-10)
        else:
            assert day.F63.isna().all()


def test_synthetic():
    con, days = make_fixture()
    try:
        engine = FeatureEngine(con)
        assert list(ACTIVE_FEATURE_IDS) == EXPECTED_IDS
        assert len(DEFERRED_FEATURE_IDS) == 7
        requested = days[-3:-1]
        panel = engine.compute(requested)
        check_panel(con, panel, requested)
        assert len(panel) == 8 and ETF not in set(panel.wind_code)
        # All 57 features against independently executed, full-history builders.
        reference = pd.concat([direct_panel(con, d, engine) for d in requested], ignore_index=True)
        assert_equal(panel, reference)
        # Sparse date requests and a corporate action, plus early warm-up.
        sparse = [days[0], days[45], requested[-1]]
        actual = engine.compute(sparse)
        expected = pd.concat([direct_panel(con, d, engine) for d in sparse], ignore_index=True)
        assert_equal(actual, expected)
        row = actual.loc[(actual.date == days[45]) & (actual.wind_code == A)].iloc[0]
        np.testing.assert_allclose(row.F04, .003 + .004*math.sin(45*.51 + len(A) + .003*10), atol=1e-12)
        first = actual.loc[actual.date == days[0]]
        assert first[["F04", "F10", "F37", "F59"]].isna().all().all()
        assert first.F45.notna().all()  # pre-EIF benchmark warm-up retained
        # Batch vs single date and subset vs full universe.
        for d in requested:
            assert_equal(engine.compute([d]), panel.loc[panel.date == d])
        subset_ids = ["F63", "F49", "F09", "F04", "F36", "F37", "F26", "F59"]
        subset = engine.compute(requested[::-1], subset_ids, wind_codes=[A])
        assert_equal(subset, panel.loc[panel.wind_code == A, [*KEYS, *subset_ids]])
        # Daily-only dispatch uses a different existing SQL source.
        assert_equal(engine.compute(requested, ["F05", "F31", "F24"]),
                     panel[[*KEYS, "F05", "F31", "F24"]])
        # Missing is not zero. Verify hand-calculable values as well.
        a = panel.loc[panel.wind_code == A]
        np.testing.assert_allclose(a.F36, .5)
        np.testing.assert_allclose(a.F37, .5)
        np.testing.assert_allclose(a.F16, .02)
        np.testing.assert_allclose(a.F17, .01)
        np.testing.assert_allclose(a.F19, .25)
        np.testing.assert_allclose(a.F28, .2)
        np.testing.assert_allclose(a.F34, .5)
        assert a[["F10", "F59", "F60"]].notna().all().all()
        c = panel.loc[panel.wind_code == C]
        assert c[["F10", "F37", "F59", "F60"]].isna().all().all()
        d = panel.loc[panel.wind_code == D]
        assert d[["F09", "F10", "F36", "F37", "F59", "F63"]].isna().all().all()
        assert panel.loc[panel.wind_code == B, "F36"].isna().all()
        # Future observations must not affect earlier features.
        con.execute("UPDATE daily_primitives SET close = close * 100, volume = volume * 100 WHERE date = ?", [days[-1]])
        con.execute("UPDATE benchmark_daily SET index_close = index_close * 100 WHERE date = ?", [days[-1]])
        con.execute("UPDATE spread_distribution SET observed_seconds = observed_seconds * 100 WHERE date = ?", [days[-1]])
        con.execute("UPDATE intraday_5min SET depth5 = depth5 * 100 WHERE date = ?", [days[-1]])
        assert_equal(engine.compute(requested), panel)
        # A missing benchmark session must not be bridged by an apparent return.
        missing_date = requested[0]
        missing_close = con.execute("SELECT index_close FROM benchmark_daily WHERE date = ?", [missing_date]).fetchone()[0]
        con.execute("DELETE FROM benchmark_daily WHERE date = ?", [missing_date])
        benchmark_gap = engine.compute(requested, ["F45", "F46", "F47", "F48", "F57", "F58", "F59", "F60"])
        assert benchmark_gap.drop(columns=KEYS).isna().all().all()
        con.execute("INSERT INTO benchmark_daily VALUES (?, ?)", [missing_date, missing_close])
        # Nonfinite raw feature output is explicitly reported and becomes missing.
        con.execute("UPDATE daily_primitives SET imbalance5_autocorr = 'NaN'::DOUBLE WHERE date = ? AND wind_code = ?", [requested[0], A])
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            invalid = engine.compute([requested[0]], ["F40"], wind_codes=[A])
        assert invalid.F40.isna().all() and engine.last_nonfinite_counts["F40"] == 1
        assert any("Nonfinite feature outputs" in str(w.message) for w in recorded)
        # Request validation and protection against key multiplication.
        assert_raises(ValueError, lambda: engine.compute([]))
        assert_raises(ValueError, lambda: engine.compute([20250230]))
        assert_raises(ValueError, lambda: engine.compute([20200101]))
        assert_raises(ValueError, lambda: engine.compute([requested[0]]*2))
        assert_raises(ValueError, lambda: engine.compute(requested, []))
        assert_raises(ValueError, lambda: engine.compute(requested, ["F01", "F01"]))
        assert_raises(KeyError, lambda: engine.compute(requested, ["F99"]))
        for fid in DEFERRED_FEATURE_IDS:
            assert_raises(NotImplementedError, lambda: engine.compute(requested, [fid]))
        assert_raises(ValueError, lambda: engine.compute(requested, wind_codes=[ETF]))
        assert_raises(ValueError, lambda: FeatureEngine(con, notional_to_cny=0))
        con.execute("INSERT INTO benchmark_daily SELECT * FROM benchmark_daily WHERE date = ?", [requested[0]])
        assert_raises(ValueError, lambda: engine.compute(requested, ["F45"]))
        con.execute("INSERT INTO daily_primitives SELECT * FROM daily_primitives WHERE date = ? AND wind_code = ?", [days[2], A])
        assert_raises(ValueError, lambda: engine.compute(requested, ["F04"]))
        # No engine-owned temporary tables left after success or failure.
        assert con.execute("SELECT COUNT(*) FROM duckdb_tables() WHERE temporary AND starts_with(table_name, '_eif_')").fetchone()[0] == 0
    finally:
        con.close()
    print("Synthetic FeatureEngine integration: PASS")


def run_real(dates, deep=False):
    """Explicit opt-in: do not run against server data during pytest discovery."""
    catalog = DataCatalog(ROOT)
    try:
        catalog.register()
        catalog.register_benchmark()
        con = catalog.con
        engine = FeatureEngine(con)
        panel = engine.compute(dates)
        print("\n=== REAL PANEL ===")
        print(f"Shape: {panel.shape}")
        print(panel.groupby("date").size().to_string())
        print("\n=== STAGE TIMINGS (seconds) ===")
        for stage, seconds in engine.last_timings.items():
            print(f"{stage:20s} {seconds:10.3f}")
        print("\n=== NONFINITE OUTPUT COUNTS (before conversion to NULL) ===")
        print({k: v for k, v in engine.last_nonfinite_counts.items() if v})
        print("\n=== FEATURE COVERAGE (%) ===")
        coverage = panel.groupby("date")[EXPECTED_IDS].count().div(panel.groupby("date").size(), axis=0)*100
        print(coverage.T.round(3).to_string())
        print("\n=== NULL / NONNULL SUMMARY ===")
        print(pd.DataFrame({"nonnull": panel[EXPECTED_IDS].count(), "missing": panel[EXPECTED_IDS].isna().sum()}).to_string())
        check_panel(con, panel, dates)
        stock = "600519.SH"
        selected = panel.loc[panel.wind_code == stock]
        assert len(selected) == len(dates), f"Missing test ticker {stock}"
        print("\n=== DIRECT F36/F37 RECONCILIATION ===")
        for date in dates:
            for fid, (sql, params) in {
                "F36": build_f36_query(date=date, wind_code=stock),
                "F37": build_f37_query(date, get_prior_sessions(con, date), wind_code=stock),
            }.items():
                direct = con.execute(sql, params).df()
                assert_equal(selected.loc[selected.date == date, [*KEYS, fid]], direct)
        if deep:
            print("\n=== DEEP FULL-HISTORY RECONCILIATION ===")
            # Deliberately expensive: original builders, unrestricted history.
            for date in dates:
                assert_equal(selected.loc[selected.date == date], direct_panel(con, date, engine, stock))
            for date in dates:
                assert_equal(engine.compute([date]), panel.loc[panel.date == date])
        print("Real-data FeatureEngine integration: PASS")
    finally:
        catalog.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true", help="Also run on project Parquet files")
    parser.add_argument("--deep", action="store_true", help="Also compare real data to full-history builders and single-date runs")
    parser.add_argument("--dates", nargs="+", type=int, default=[20261029, 20261030])
    args = parser.parse_args()
    if args.deep and not args.real:
        parser.error("--deep requires --real")
    test_synthetic()
    if args.real:
        run_real(args.dates, deep=args.deep)
