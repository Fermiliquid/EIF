
from pathlib import Path

from eif.catalog import DataCatalog
from eif.universe import register_equity_view


ROOT = Path(__file__).resolve().parents[1]


def audit_absolute_units(con):

    df = con.execute("""
        WITH reference (
            date, wind_code,
            ref_close, ref_volume, ref_notional
        ) AS (
            VALUES
                (20250729, '002594.SZ',
                 111.42, 38740000, 4323000000),

                (20260729, '002594.SZ',
                 94.85, 51450000, 4892000000),

                (20250219, '002324.SZ',
                 9.92, 17520000, 172000000),

                (20241227, '603601.SH',
                 3.43, 12930000, 44389400)
        )

        SELECT
            r.date,
            r.wind_code,

            p.close,
            p.volume,
            p.notional,

            r.ref_close
                / NULLIF(p.close, 0) AS price_scale,

            r.ref_volume
                / NULLIF(p.volume, 0) AS volume_scale,

            r.ref_notional
                / NULLIF(p.notional, 0) AS notional_scale,

            p.notional
                / NULLIF(p.volume, 0) AS vwap

        FROM reference AS r

        LEFT JOIN equity_daily_primitives AS p
            USING (date, wind_code)

        ORDER BY date, wind_code
    """).df()

    print("\n=== ABSOLUTE UNIT VERIFICATION ===")
    print(df.to_string(index=False))


def audit_vwap(con):

    df = con.execute("""
        WITH base AS (

            SELECT
                date,
                wind_code,
                low,
                high,
                notional / volume AS vwap

            FROM equity_daily_primitives

            WHERE volume > 0
              AND notional > 0
              AND low > 0
              AND high >= low
              AND close BETWEEN low AND high
              AND ISFINITE(volume)
              AND ISFINITE(notional)
              AND ISFINITE(low)
              AND ISFINITE(high)
              AND ISFINITE(close)

        )

        SELECT
            date // 10000 AS year,
            RIGHT(wind_code, 2) AS exchange,

            COUNT(*) AS n_rows,

            ROUND(
                100.0 * AVG(
                    (vwap BETWEEN low AND high)::INT
                ), 4
            ) AS valid_vwap_pct,

            ROUND(
                100.0 * AVG(
                    (vwap BETWEEN low - 0.01
                              AND high + 0.01)::INT
                ), 4
            ) AS tolerance_pct

        FROM base

        GROUP BY year, exchange
        ORDER BY year, exchange
    """).df()

    print("\n=== VWAP CONSISTENCY ===")
    print(df.to_string(index=False))


def main():

    catalog = DataCatalog(ROOT)

    try:
        catalog.register()
        con = catalog.con

        register_equity_view(con)

        audit_absolute_units(con)
        audit_vwap(con)

    finally:
        catalog.close()


if __name__ == "__main__":
    main()
