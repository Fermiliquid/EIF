"""Build daily feature checkpoints, then consolidate them into one Parquet file."""
import argparse
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq

from eif.catalog import DataCatalog
from eif.engine import FeatureEngine
from eif.store import FeatureStore
from eif.universe import register_equity_view


ROOT = Path(__file__).resolve().parents[1]


def build_daily_files(engine, store, dates, batch_size=20):
    """Compute only dates not already saved in the store."""
    saved = set(store.available_dates())
    pending = [date for date in dates if date not in saved]
    print(f"Already saved: {len(dates) - len(pending)}; pending: {len(pending)}")

    for i in range(0, len(pending), batch_size):
        batch = pending[i:i + batch_size]
        started = perf_counter()
        panel = engine.compute(dates=batch)
        store.write(panel)
        print(f"{batch[0]}-{batch[-1]}: {len(panel):,} rows; "
              f"{min(i + batch_size, len(pending))}/{len(pending)} new dates; "
              f"{perf_counter() - started:.2f}s", flush=True)


def consolidate(store, expected_counts, output, con):
    """Stream daily files into a single file; audit before publishing it."""
    dates = sorted(expected_counts)
    if not dates or not set(dates) <= set(store.available_dates()):
        raise ValueError("Missing daily feature files; cannot consolidate")

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".parquet.tmp")
    # Embed the store's configuration so the combined file is self-describing.
    schema = store.schema.with_metadata({
        b"eif_metadata": (store.path / "metadata.json").read_bytes()
    })
    total = 0
    missing = {fid: 0 for fid in store.feature_ids}

    try:
        with pq.ParquetWriter(temp, schema, compression="zstd") as writer:
            for date in dates:
                path = store.path / f"date={date}.parquet"
                table = pq.ParquetFile(path).read()
                if not table.schema.remove_metadata().equals(store.schema):
                    raise ValueError(f"Unexpected schema: {path}")
                codes = table["wind_code"].to_pylist()
                if (table.num_rows != expected_counts[date]
                        or set(table["date"].to_pylist()) != {date}
                        or None in codes or codes != sorted(set(codes))):
                    raise ValueError(f"Invalid daily keys or row count: {path}")

                # One row group per date: convenient for date-range reads.
                writer.write_table(table.replace_schema_metadata(schema.metadata),
                                   row_group_size=table.num_rows)
                total += table.num_rows
                for fid in store.feature_ids:
                    missing[fid] += table[fid].null_count

        # Daily row counts and uniqueness were checked above. A one-way key
        # difference is sufficient to establish exact equality of key sets.
        unexpected = con.execute("""
            SELECT COUNT(*) FROM (
                SELECT date, wind_code
                FROM read_parquet(?, hive_partitioning=false)
                EXCEPT
                SELECT date, wind_code FROM equity_daily_primitives
                WHERE date BETWEEN ? AND ?
            ) AS extra_keys
        """, [str(temp), dates[0], dates[-1]]).fetchone()[0]
        result = pq.ParquetFile(temp)
        if (unexpected or result.metadata.num_rows != total
                or result.metadata.num_row_groups != len(dates)
                or not result.schema_arrow.equals(schema, check_metadata=True)):
            raise ValueError("Combined Parquet failed integrity audit")
        result.close()
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)

    print(f"\nSaved: {output}")
    print(f"Shape: ({total}, {len(store.columns)})")
    print(f"Trading dates: {len(dates)}")
    print(f"Size: {output.stat().st_size / 1024**3:.3f} GiB")
    print("\nFeature coverage (%):")
    for fid, count in missing.items():
        print(f"{fid}: {100 * (1 - count / total):.3f}")
    print("Full selected-date key and schema audit: PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--limit", type=int, help="Pilot: first N trading sessions")
    parser.add_argument("--output", type=Path, help="Alternative consolidated file path")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch size and limit must be positive")

    catalog = DataCatalog(ROOT)
    try:
        catalog.register()
        catalog.register_benchmark()
        con = catalog.con
        register_equity_view(con)
        # Calendar and counts come from the observed data, not weekdays.
        rows = con.execute("""
            SELECT c.date, COALESCE(e.n, 0)
            FROM (SELECT DISTINCT date FROM daily_primitives
                  WHERE date IS NOT NULL) AS c
            LEFT JOIN (SELECT date, COUNT(*) AS n FROM equity_daily_primitives
                       GROUP BY date) AS e USING (date)
            ORDER BY c.date
        """).fetchall()
        expected_counts = {int(d): int(n) for d, n in rows[:args.limit]}
        if not expected_counts or min(expected_counts.values()) == 0:
            raise ValueError("Empty calendar or an observed date has no eligible equity rows")
        dates = list(expected_counts)
        print(f"Selected sessions: {len(dates)} ({dates[0]}–{dates[-1]})")

        engine = FeatureEngine(con)
        store = FeatureStore(ROOT / "data/features/v1",
                             source_id="eif-baseline-2017-2026-v1",
                             engine_options=engine.daily_options)
        output = args.output or store.path / (
            "features_preview.parquet" if args.limit is not None else "features_all.parquet"
        )
        # Keep the combined file separate from resumable daily checkpoints.
        if (output.suffix != ".parquet" or output.name.startswith("date=")):
            raise ValueError("Output must be a non-date=*.parquet file")
        build_daily_files(engine, store, dates, args.batch_size)
        consolidate(store, expected_counts, output, con)
    finally:
        catalog.close()


if __name__ == "__main__":
    main()
