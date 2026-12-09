
from pathlib import Path

from eif.catalog import DataCatalog
from eif.universe import register_equity_view


ROOT = Path(__file__).resolve().parents[1]


# ==================================================
# 1. Construct equity price history
# ==================================================

def prepare_price_history(con):

    con.execute("""
        CREATE OR REPLACE TEMP TABLE price_audit AS

        WITH calendar AS (

            SELECT
                date,
                ROW_NUMBER() OVER (
                    ORDER BY date
                ) AS session_idx

            FROM (
                SELECT DISTINCT date
                FROM daily_primitives
                WHERE date IS NOT NULL
            )

        ),

        base AS (

            SELECT
                p.date,
                p.wind_code,
                c.session_idx,
                p.close,
                p.prev_close,
                p.volume

            FROM equity_daily_primitives AS p

            JOIN calendar AS c
                USING (date)

        ),

        history AS (

            SELECT
                *,
                LAG(date) OVER w AS previous_date,
                LAG(close) OVER w AS previous_actual_close,
                LAG(volume) OVER w AS previous_volume,
                LAG(session_idx) OVER w AS previous_session_idx

            FROM base

            WINDOW w AS (
                PARTITION BY wind_code
                ORDER BY session_idx
            )

        )

        SELECT
            *,

            CASE
                WHEN previous_session_idx IS NULL
                    THEN 'first_observation'

                WHEN previous_session_idx != session_idx - 1
                    THEN 'missing_session'

                WHEN NOT COALESCE(
                    close > 0
                    AND prev_close > 0
                    AND previous_actual_close > 0
                    AND ISFINITE(close)
                    AND ISFINITE(prev_close)
                    AND ISFINITE(previous_actual_close),
                    FALSE
                )
                    THEN 'invalid_price'

                WHEN NOT COALESCE(
                    volume > 0
                    AND previous_volume > 0
                    AND ISFINITE(volume)
                    AND ISFINITE(previous_volume),
                    FALSE
                )
                    THEN 'nontrading_or_invalid_volume'

                ELSE 'comparable'

            END AS quality

        FROM history
    """)


# ==================================================
# 2. Calculate comparable returns
# ==================================================

def prepare_reference_returns(con):

    con.execute("""
        CREATE OR REPLACE TEMP VIEW reference_returns AS

        SELECT
            date,
            wind_code,
            previous_date,
            previous_actual_close,
            prev_close,
            close,

            prev_close / previous_actual_close - 1
                AS reference_difference,

            LN(close / previous_actual_close)
                AS raw_return,

            LN(close / prev_close)
                AS reference_return

        FROM price_audit

        WHERE quality = 'comparable'
    """)


# ==================================================
# 3. Audit data quality
# ==================================================

def audit_quality(con):

    df = con.execute("""
        SELECT
            quality,
            COUNT(*) AS n_rows,
            ROUND(
                100.0 * COUNT(*) / SUM(COUNT(*)) OVER (),
                4
            ) AS percentage

        FROM price_audit

        GROUP BY quality
        ORDER BY n_rows DESC
    """).df()

    print("\n=== PRICE HISTORY QUALITY ===")
    print(df.to_string(index=False))


# ==================================================
# 4. Audit reference-price discrepancies
# ==================================================

def audit_reference(con):

    df = con.execute("""
        SELECT
            COUNT(*) AS comparable_rows,

            COUNT(*) FILTER (
                WHERE ABS(prev_close - previous_actual_close)
                    > 0.005
            ) AS difference_over_half_cent,

            COUNT(*) FILTER (
                WHERE ABS(reference_difference) > 0.01
            ) AS difference_over_1pct,

            COUNT(*) FILTER (
                WHERE ABS(reference_difference) > 0.10
            ) AS difference_over_10pct,

            MEDIAN(ABS(reference_difference))
                AS median_abs_difference

        FROM reference_returns
    """).df()

    print("\n=== REFERENCE PRICE AGREEMENT ===")
    print(df.T.to_string(header=False))

    df = con.execute("""
        SELECT *
        FROM reference_returns

        ORDER BY ABS(reference_difference) DESC
        LIMIT 20
    """).df()

    print("\n=== LARGEST REFERENCE DISCREPANCIES ===")
    print(df.to_string(index=False))


# ==================================================
# 5. Export representative observations
# ==================================================

def export_samples(con):

    df = con.execute("""
        WITH classified AS (

            SELECT
                *,
                CAST(FLOOR(date / 10000) AS INTEGER) AS year,
                RIGHT(wind_code, 2) AS exchange,

                CASE
                    WHEN ABS(reference_difference) > 0.10
                        THEN 'large'

                    WHEN ABS(reference_difference) > 0.01
                        THEN 'moderate'

                    WHEN ABS(prev_close - previous_actual_close)
                        > 0.005
                        THEN 'small'

                    ELSE 'agreement'

                END AS discrepancy_group

            FROM reference_returns

        )

        SELECT *

        FROM classified

        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY year, exchange, discrepancy_group
            ORDER BY HASH(date, wind_code)
        ) <= 3

        ORDER BY year, exchange, discrepancy_group, date
    """).df()

    output = ROOT / "logs" / "price_reference_samples.csv"

    output.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output, index=False)

    print(f"\nExported {len(df)} samples to {output}")



def audit_return_tails(con):

    df = con.execute("""
        SELECT
            COUNT(*) AS n_rows,

            COUNT(*) FILTER (
                WHERE ABS(reference_return) > LN(1.2)
            ) AS extreme_reference_returns,

            COUNT(*) FILTER (
                WHERE ABS(reference_return) > LN(1.5)
            ) AS severe_reference_returns,

            COUNT(*) FILTER (
                WHERE reference_difference > 0.01
            ) AS positive_reference_discrepancies

        FROM reference_returns
    """).df()

    print("\n=== RETURN TAIL SUMMARY ===")
    print(df.T.to_string(header=False))

    df = con.execute("""
        SELECT *
        FROM reference_returns

        ORDER BY ABS(reference_return) DESC
        LIMIT 20
    """).df()

    print("\n=== LARGEST ADJUSTED RETURNS ===")
    print(df.to_string(index=False))




# ==================================================
# 6. Main
# ==================================================

def main():

    catalog = DataCatalog(ROOT)

    try:
        catalog.register()
        con = catalog.con

        register_equity_view(con)

        print("Preparing equity price history...")

        prepare_price_history(con)
        prepare_reference_returns(con)

        audit_quality(con)
        audit_reference(con)
        audit_return_tails(con)
        export_samples(con)

    finally:
        catalog.close()


if __name__ == "__main__":
    main()
