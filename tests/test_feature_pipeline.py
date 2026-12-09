from pathlib import Path
from eif.catalog import DataCatalog



PROJECT_ROOT = Path(__file__).resolve().parents[1]


catalog = DataCatalog(PROJECT_ROOT)

try:
    catalog.register()
    con = catalog.con

    summary = con.execute("""
    SELECT 
        COUNT(*) AS total_rows,
        COUNT(DISTINCT date) AS trading_days,
        COUNT(DISTINCT wind_code) AS companies,
        MIN(date) AS first_date,
        MAX(date) AS last_date,
    FROM daily_primitives
""").df()

    print("=== DATASET SUMMARY ===")
    print(summary.to_string(index=False))

    # 2. Reconstruct one company's history
    stock = "000001.SZ"

    history = con.execute("""
        SELECT
            date,
            wind_code,
            close,
            spread_mean,
            depth5_mean,
            rv_5m
        FROM daily_primitives
        WHERE wind_code = ?
        ORDER BY date
        LIMIT 10
    """, [stock]).df()

    print("\n=== STOCK HISTORY ===")
    print(history.to_string(index=False))


except:
    catalog.close()

