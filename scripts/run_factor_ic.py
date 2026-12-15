"""Audit features_all.parquet and compute discovery-split IC / ICIR for 46 stock features."""

from pathlib import Path 

import numpy as np 
import pandas as pd 


from eif.analysis import (
    STOCK_FEATURE_IDS,
    attach_forward_return,
    audit_panel,
    compute_daily_ic,
    slice_date_split,
    summarize_ic,
    summarize_ic_by_year
)


HORIZON = 10
TARGET_COL = f"y_fwd_{HORIZON}"
TARGET_DATE_COL = "target_date"

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/features/v1/features_all.parquet"
OUT_DIR = ROOT / f"reports/factor_analysis/h{HORIZON}"

# Frozen discovery split (validation: 2023-2024, untouched test: 2025-2026).

DISCOVERY_START = 20170101
DISCOVERY_END = 20221231
MIN_STOCKS = 30





def print_sanity_checks(
        rank_df: pd.DataFrame
) -> None:
    """Check exact mathematical invariances implied by feature definitions."""
    # Subtracting a daily market constant (F45, F47) or taking PRank (F63)
    # cannot change cross-sectional Spearman Rank IC on identical valid rows.    
    checks = [
        ("F04", "F57"),  # F57 = F04 - F45
        ("F09", "F58"),  # F58 = F09 - F47
        ("F09", "F63"),  # F63 = PRank(F09)
    ]
    print("\n=== MATHEMATICAL SANITY CHECKS (MAX ABS DAILY RANK-IC DIFF) ===")
    for f1, f2 in checks:
        diff = (rank_df[f1] - rank_df[f2]).abs().max()
        print(f"|RankIC({f1}) - RankIC({f2})| = {diff:.2e}  (expected ~0)")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading {DATA_PATH} ...")
    df = pd.read_parquet(DATA_PATH)

    # ------------------------------------------------------------------
    # Step 1: Full-panel data hygiene audit (no future targets used)
    # ------------------------------------------------------------------
    # Yearly coverage, meta data of features, if market_constancy > 1, market common feature is not consistent
    yearly, feature_audit, market_constancy = audit_panel(df)
    feature_audit.to_csv(OUT_DIR / "audit_features_full.csv", index=False)

    print("\n=== YEARLY PANEL COVERAGE (FULL 2017-2026) ===")
    print(yearly.to_string())   

    bad_market = {k: v for k, v in market_constancy.items() if v > 1}
    print("\n=== MARKET-COMMON CONSTANCY CHECK ===")
    print("PASS (all 11 features constant within day)" if not bad_market else f"FAIL: {bad_market}")

    bad_inf = feature_audit.loc[feature_audit["n_inf"] > 0]
    print(f"Features with +/-inf values: {len(bad_inf)}")

    print("\n=== LOWEST COVERAGE FEATURES (FULL PANEL) ===")
    print(
        feature_audit.sort_values("coverage_pct")
        .head(10)[["feature_id", "name", "coverage_pct", "p01", "p50", "p99"]]
        .to_string(index=False)
    )

    # ------------------------------------------------------------------
    # Step 2: Attach exact forward return and audit target quality
    # ------------------------------------------------------------------
    df = attach_forward_return(
        df,
        horizon=HORIZON,
        return_col="F04",
        target_col=TARGET_COL,
        target_data_col=TARGET_DATE_COL
    )
    # filter the date which do not have complete horizon window
    has_window = df[TARGET_DATE_COL] > 0
    y_all = df.loc[has_window, TARGET_COL].dropna()
    q = y_all.quantile([0.01, 0.05, 0.50, 0.95, 0.99])
    print(f"\n=== TARGET ({TARGET_COL}: {HORIZON}-session cumulative log return) AUDIT ===")
    print(f"Valid target coverage (excl. final {HORIZON} days): {100.0 * len(y_all) / has_window.sum():.3f}%")
    print(f"Target mean / std: {y_all.mean():.6f} / {y_all.std():.6f}")
    print("Target quantiles : " + ", ".join(f"p{int(k*100):02d}={v:.4f}" for k, v in q.items()))




    # ------------------------------------------------------------------
    # Step 3: Slice strictly to Discovery (2017-2022) with automatic H-day boundary embargo
    # ------------------------------------------------------------------

    discovery = slice_date_split(
        df, 
        DISCOVERY_START, 
        DISCOVERY_END,
        target_date_col=TARGET_DATE_COL
    )
    print(
    f"\nDiscovery split (H={HORIZON}): {len(discovery):,} rows, "
    f"{discovery['date'].nunique():,} sessions "
    f"({discovery['date'].min()} to {discovery['date'].max()})" 
    )


    pearson_df, rank_df, count_df = compute_daily_ic(
        discovery, 
        feature_ids=STOCK_FEATURE_IDS, 
        target_col=TARGET_COL,
        min_stocks=MIN_STOCKS,
    )

    print_sanity_checks(rank_df)

    summary = summarize_ic(pearson_df, rank_df, count_df, horizon=HORIZON)
    yearly_rank_mean, yearly_rank_icir = summarize_ic_by_year(rank_df)

    # Save reproducible artifacts
    pearson_df.to_parquet(OUT_DIR / "daily_pearson_ic_discovery.parquet")
    rank_df.to_parquet(OUT_DIR / "daily_rank_ic_discovery.parquet")
    count_df.to_parquet(OUT_DIR / "daily_pair_counts_discovery.parquet")
    summary.to_csv(OUT_DIR / "ic_summary_discovery.csv", index=False)
    yearly_rank_mean.to_csv(OUT_DIR / "yearly_rank_ic_mean_discovery.csv")
    yearly_rank_icir.to_csv(OUT_DIR / "yearly_rank_icir_discovery.csv")



    print("\n=== TOP 15 STOCK FEATURES BY |RANK ICIR| (DISCOVERY 2017-2022) ===")
    cols = [
        "feature_id", "name", "valid_days", "avg_stocks",
        "rank_ic_mean", "rank_icir_daily", "rank_icir_nonoverlap", "rank_pos_pct",
        "pearson_ic_mean", "pearson_icir_daily",
    ]
    print(summary[cols].head(15).to_string(index=False))

    print("\n=== YEARLY RANK ICIR FOR TOP 10 FEATURES ===")
    top10 = summary["feature_id"].head(10).tolist()
    print(yearly_rank_icir.loc[top10].round(3).to_string())

    print(f"\nSaved all results to {OUT_DIR}")


if __name__ == "__main__":
    main()






    