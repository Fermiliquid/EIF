"""Assemble the active EIF features using the existing DuckDB query builders.

The caller owns the DuckDB connection and registers the raw catalog views.
Only the returned panel is converted to pandas. No files are written here.
"""
from collections.abc import Sequence
from datetime import datetime
from time import perf_counter
from uuid import uuid4
import math
import warnings

import pandas as pd
from duckdb import DuckDBPyConnection

from eif.feature_registry import FeatureRegistry
from eif.features.daily import get_daily_expressions, build_daily_query
from eif.features.rolling import (
    ROLLING_EXPRESSIONS, PRICE_ROLLING_EXPRESSIONS,
    build_rolling_query, build_price_rolling_query,
)
from eif.features.intraday import build_f36_query
from eif.features.distribution import get_prior_sessions, build_f37_query
from eif.features.market import (
    MARKET_FEATURE_IDS, BENCHMARK_FEATURE_IDS,
    build_market_query, build_benchmark_query,
)
from eif.universe import register_equity_view
from eif.price_history import register_price_history

DEFERRED_FEATURE_IDS = frozenset({
    "F25", "F30", "F33", "F52", "F61", "F62", "F64",
})
ACTIVE_FEATURE_IDS = tuple(
    fid for fid in FeatureRegistry().ids() if fid not in DEFERRED_FEATURE_IDS
)
KEYS = ("date", "wind_code")
# F10 and F06 require earlier adjusted closes, not merely return windows.
LOOKBACK_SESSIONS = 60


def _date(value: int) -> int:
    """Validate the project's integer YYYYMMDD date convention."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Expected integer YYYYMMDD date, got {value!r}")
    if len(str(value)) != 8:
        raise ValueError(f"Invalid date: {value}")
    datetime.strptime(str(value), "%Y%m%d")
    return value


class FeatureEngine:
    """Batch feature assembly on a caller-owned catalog connection.

    Parameters are explicit research conventions, not independent verification.
    Instances are intended for serial use on one connection.
    """

    def __init__(
        self, con: DuckDBPyConnection, *,
        prev_close_verified: bool = True,
        volume_to_shares: float = 1.0,
        notional_to_cny: float = 1.0,
    ):
        if not prev_close_verified:
            raise ValueError("The current baseline requires the approved reference-price convention")
        for name, scale in (("volume_to_shares", volume_to_shares),
                            ("notional_to_cny", notional_to_cny)):
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError(f"{name} must be finite and positive")
        self.con = con
        self.daily_options = dict(
            prev_close_verified=prev_close_verified,
            volume_to_shares=volume_to_shares,
            notional_to_cny=notional_to_cny,
        )
        self.notional_to_cny = notional_to_cny
        self.registry = FeatureRegistry()
        self.groups = {
            "daily": set(get_daily_expressions(**self.daily_options)),
            "activity": set(ROLLING_EXPRESSIONS) - DEFERRED_FEATURE_IDS,
            "price_rolling": set(PRICE_ROLLING_EXPRESSIONS),
            "intraday": {"F36"},
            "distribution": {"F37"},
            "market": set(MARKET_FEATURE_IDS),
            "benchmark": set(BENCHMARK_FEATURE_IDS),
        }
        assigned = [fid for group in self.groups.values() for fid in group]
        if len(assigned) != len(set(assigned)) or set(assigned) != set(ACTIVE_FEATURE_IDS):
            raise RuntimeError("Feature routing must cover the active registry exactly once")
        self.last_timings: dict[str, float] = {}
        self.last_nonfinite_counts: dict[str, int] = {}

    def _select_features(self, feature_ids: Sequence[str] | None) -> list[str]:
        ids = list(ACTIVE_FEATURE_IDS if feature_ids is None else feature_ids)
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("Request nonempty, unique feature IDs")
        for fid in ids:
            self.registry.get(fid)  # Unknown ID: KeyError, as in existing registry.
            if fid not in ACTIVE_FEATURE_IDS:
                raise NotImplementedError(f"{fid} is deferred in the current baseline")
        return ids

    def compute(
        self, dates: Sequence[int], feature_ids: Sequence[str] | None = None,
        *, wind_codes: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Return one row per selected equity-date, in date/code order.

        Output filters do not restrict the universe used to calculate market
        statistics. Requested feature order is preserved. SQL NULL becomes
        pandas NaN; nonfinite outputs are explicitly counted and set to NULL.
        """
        started = perf_counter()
        self.last_timings = {}
        self.last_nonfinite_counts = {}
        ids = self._select_features(feature_ids)
        days = sorted(_date(d) for d in dates)
        if not days or len(days) != len(set(days)):
            raise ValueError("Request nonempty, unique trading dates")
        codes = None if wind_codes is None else list(wind_codes)
        if codes is not None and (not codes or any(not isinstance(c, str) or not c for c in codes)
                                  or len(codes) != len(set(codes))):
            raise ValueError("Request nonempty, unique stock identifiers")
        groups = {name: [fid for fid in ids if fid in members]
                  for name, members in self.groups.items()}
        con = self.con
        prefix = "_eif_" + uuid4().hex
        created: list[str] = []

        def create(name: str, sql: str, params=()) -> str:
            table = f"{prefix}_{name}"
            con.execute(f"CREATE TEMP TABLE {table} AS {sql}", list(params))
            created.append(table)
            return table

        try:
            register_equity_view(con)
            # Reject duplicate equity keys anywhere in the causal history:
            # they can corrupt LAG, RANGE counts and cross-sectional statistics.
            bad = con.execute("""
                SELECT date, wind_code FROM equity_daily_primitives
                WHERE date IS NULL OR date <= ?
                GROUP BY date, wind_code
                HAVING date IS NULL OR COUNT(*) > 1 LIMIT 1
            """, [days[-1]]).fetchone()
            if bad is not None:
                raise ValueError(f"Invalid or duplicate equity key: {bad}")

            calendar = [r[0] for r in con.execute("""
                SELECT DISTINCT date FROM daily_primitives
                WHERE date IS NOT NULL AND date <= ? ORDER BY date
            """, [days[-1]]).fetchall()]
            positions = {d: i for i, d in enumerate(calendar)}
            absent = [d for d in days if d not in positions]
            if absent:
                raise ValueError(f"Unavailable trading dates: {absent}")
            start = calendar[max(0, positions[days[0]] - LOOKBACK_SESSIONS)]

            target_sql = """
                SELECT date, wind_code FROM equity_daily_primitives
                WHERE date IN (SELECT UNNEST(CAST(? AS INTEGER[])))
            """
            target_params = [days]
            if codes is not None:
                target_sql += " AND wind_code IN (SELECT UNNEST(CAST(? AS VARCHAR[])))"
                target_params.append(codes)
            target = create("target", target_sql, target_params)
            n_target = con.execute(f"SELECT COUNT(*) FROM {target}").fetchone()[0]
            # Fail rather than silently return an incomplete requested date set.
            if con.execute(f"SELECT COUNT(DISTINCT date) FROM {target}").fetchone()[0] != len(days):
                raise ValueError("At least one requested date has no selected equity rows")
            if codes is not None:
                present = {r[0] for r in con.execute(f"SELECT DISTINCT wind_code FROM {target}").fetchall()}
                if present != set(codes):
                    raise ValueError(f"Unavailable requested equities: {sorted(set(codes) - present)}")

            self.last_timings["prepare_keys"] = perf_counter() - started
            # Price history is constructed from its original full causal history,
            # then sliced. Do not rebase or cut the source before segmentation.
            price_needed = bool(set(groups["daily"]) & {"F01", "F02", "F03", "F04"}
                                or groups["price_rolling"] or groups["market"] or groups["benchmark"])
            price_table = None
            if price_needed:
                t0 = perf_counter()
                register_price_history(con)
                price_table = create("price", """
                    SELECT * FROM equity_price_history WHERE date BETWEEN ? AND ?
                """, [start, days[-1]])
                self.last_timings["price_history"] = perf_counter() - t0

            if groups["benchmark"]:
                bad = con.execute("""
                    SELECT date FROM benchmark_daily WHERE date IS NULL OR date <= ?
                    GROUP BY date HAVING date IS NULL OR COUNT(*) > 1 LIMIT 1
                """, [days[-1]]).fetchone()
                if bad is not None:
                    raise ValueError(f"Invalid or duplicate benchmark date: {bad}")

            activity_table = None
            if groups["activity"]:
                activity_table = create("activity_source", """
                    SELECT date, wind_code, volume, notional, depth5_mean
                    FROM daily_primitives WHERE date BETWEEN ? AND ?
                """, [start, days[-1]])

            tables = []

            def collect(name, fids, queries, *, price_scope=False, activity_scope=False):
                """Run each batch query once; only intraday/distribution use date queries."""
                t0 = perf_counter()
                table = f"{prefix}_{name}"
                for sql, params in queries:
                    # Query-local CTEs shadow relation names for bounded windows;
                    # registered catalog views are never replaced by sliced data.
                    cte = ""
                    if price_scope:
                        cte = f"WITH equity_price_history AS (SELECT * FROM {price_table}) "
                    elif activity_scope:
                        cte = f"WITH daily_primitives AS (SELECT * FROM {activity_table}) "
                    statement = (cte + f"SELECT q.* FROM ({sql}) AS q "
                                 f"INNER JOIN {target} AS t USING (date, wind_code)")
                    if table not in created:
                        con.execute(f"CREATE TEMP TABLE {table} AS {statement}", list(params))
                        created.append(table)
                    else:
                        con.execute(f"INSERT INTO {table} {statement}", list(params))
                # Each existing builder promises one row per target key, even
                # when a feature is undefined. Missing output rows are a bug.
                n, distinct = con.execute(f"""
                    SELECT COUNT(*), COUNT(DISTINCT (date, wind_code)) FROM {table}
                """).fetchone()
                if n != n_target or distinct != n_target:
                    raise ValueError(f"{name}: key mismatch; expected {n_target}, got {n} rows / {distinct} keys")
                alias = f"g{len(tables)}"
                tables.append((table, alias, fids))
                self.last_timings[name] = perf_counter() - t0

            fids = groups["daily"]
            if fids:
                scope = bool(set(fids) & {"F01", "F02", "F03", "F04"})
                collect("daily", fids, [(build_daily_query(fids, **self.daily_options), [])],
                        price_scope=scope)
            fids = groups["activity"]
            if fids:
                collect("activity", fids, [build_rolling_query(fids)], activity_scope=True)
            fids = groups["price_rolling"]
            if fids:
                collect("price_rolling", fids,
                        [build_price_rolling_query(fids, notional_to_cny=self.notional_to_cny)],
                        price_scope=True)
            fids = groups["intraday"]
            if fids:
                collect("intraday", fids, (build_f36_query(date=d) for d in days))
            fids = groups["distribution"]
            if fids:
                collect("distribution", fids, (build_f37_query(d, get_prior_sessions(con, d)) for d in days))
            fids = groups["market"]
            if fids:
                collect("market", fids, [build_market_query(fids, notional_to_cny=self.notional_to_cny)],
                        price_scope=True)
            fids = groups["benchmark"]
            if fids:
                collect("benchmark", fids, [build_benchmark_query(fids)], price_scope=True)

            t0 = perf_counter()
            owners = {fid: alias for _, alias, fids in tables for fid in fids}
            joins = " ".join(f"LEFT JOIN {table} {alias} USING (date, wind_code)"
                             for table, alias, _ in tables)
            source = f"FROM {target} t {joins}"
            # Count nonfinite values before replacing them with SQL NULL. Never
            # turn an undefined value into an economically meaningful zero.
            casts = {fid: f"CAST({owners[fid]}.{fid} AS DOUBLE)" for fid in ids}
            counts_sql = ", ".join(f"COUNT(*) FILTER (WHERE NOT ISFINITE({casts[fid]}))" for fid in ids)
            counts = con.execute(f"SELECT {counts_sql} {source}").fetchone()
            self.last_nonfinite_counts = dict(zip(ids, counts))
            nonfinite = {fid: n for fid, n in self.last_nonfinite_counts.items() if n}
            if nonfinite:
                warnings.warn(f"Nonfinite feature outputs converted to NULL: {nonfinite}", RuntimeWarning)
            columns = ", ".join(f"CASE WHEN ISFINITE({casts[fid]}) THEN {casts[fid]} END AS {fid}"
                                for fid in ids)
            panel = con.execute(f"""
                SELECT t.date, t.wind_code, {columns} {source}
                ORDER BY t.date, t.wind_code
            """).df()
            if (len(panel) != n_target or list(panel.columns) != [*KEYS, *ids]
                    or panel.duplicated(list(KEYS)).any()):
                raise RuntimeError("Final panel failed schema or key validation")
            self.last_timings["assemble"] = perf_counter() - t0
            return panel
        finally:
            for table in reversed(created):
                con.execute(f"DROP TABLE IF EXISTS {table}")
            self.last_timings["total"] = perf_counter() - started
