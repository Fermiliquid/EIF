"""
Step 1 of outlier diagnostics: Triage all 46 stock-varying features on H=10 discovery data.

Reads ONLY the two summary CSVs already generated under reports/factor_analysis/h10/:
  - ic_summary_nonoverlap_discovery.csv
  - audit_features_full.csv

Usage:
    PYTHONPATH=src python scripts/03_analysis/diagnose_01_triage.py
"""
from pathlib import Path 
import numpy as np
import pandas as pd 


# ---------------------------------------------------------------------------
# 1. Paths & Configuration
# ---------------------------------------------------------------------------

def find_repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").exists():
            return parent 
    raise FileNotFoundError("Could not find pyproject.toml above this script")


ROOT = find_repo_root()
H10_DIR = ROOT / "reports/factor_analysis/h10"
OUT_DIR = H10_DIR / "outlier_diagostics"

IC_CSV = H10_DIR / "ic_summary_nonoverlap_discovery.csv"
AUDIT_CSV = H10_DIR / "audit_features_full.csv"

# 11 market-common features (constant across stocks within a day -> no cross-sectional IC)
MARKET_COMMON_IDS = {
    "F45", "F46", "F47", "F48", "F49", "F50",
    "F51", "F53", "F54", "F55", "F56",
}

# Simple, expliciti triage thresholds
MIN_SIGNAL_IC = 0.005       # Noise floor: ignore sign flips when both ICs are tiny
MIN_COLLAPSE_RANK = 0.008   # Only flag Pearson collapse when Rank IC is meaningful
INFLATED_RATIO = 1.5        # |Pearson IC| / |Rank IC| > 1.5
COLLAPSED_RATIO = 0.5       # |Pearson IC| / |Rank IC| < 0.5


# ---------------------------------------------------------------------------
# 2. Classification Rule
# ---------------------------------------------------------------------------

def classify_feature(row: pd.Series) -> str:
    """Assign one feature to one of the four diagonostic buckets."""
    r = row["rank_ic_mean"]
    p = row["pearson_ic_mean"]

    if pd.isna(r) or pd.isna(p):
        return "0_missing"
    
    # Bucket 1: Opposite signs above noise floor 
    if (r * p < 0) and max(abs(r), abs(p)) >= MIN_SIGNAL_IC:
        return "1_opposite_sign"

    # if Rank IC itself is tiny, the ratio |p| > |r| is unstable -> do not over-flag
    if abs(r) < MIN_SIGNAL_IC:
        return "4_well_behaved"

    ratio = abs(p) / abs(r)

    # Bucket 2: Extreme tail inflates Peasons IC relative to Rank IC
    if ratio > INFLATED_RATIO:
        return "2_pearson_inflated"

    # Bucket 3: Heavy tail crushes Pearson IC relative to Rank IC
    if ratio < COLLAPSED_RATIO:
        return "3_pearson_collapsed"

    # Bucket 4: Linear and rank signals agree reasonably well
    return "4_well_behaved"

# ---------------------------------------------------------------------------
# 3. Main Workflow
# ---------------------------------------------------------------------------


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load both summary CSVs 
    ic = pd.read_csv(IC_CSV)
    audit = pd.read_csv(AUDIT_CSV)
    assert len(ic) == 46, f"Expected 46 stock-varying features, got {len(ic)}"

    df = ic[[
       "feature_id", "family", "name",
        "rank_ic_mean", "rank_icir",
        "pearson_ic_mean", "pearson_icir", 
    ]].copy()

    # Amplitude ratio |Pearson IC| / |Rank IC| and bucket assignment
    df["amp_ratio"] = np.where(
        df["rank_ic_mean"].abs() >= 1e-6,
        df["pearson_ic_mean"].abs() / df["rank_ic_mean"].abs(),
        np.nan
    )
    df["bucket"] = df.apply(classify_feature, axis=1)

    # Join distribution stats from audit_feature_full.csv 
    audit_cols = ["feature_id", "coverage_pct", "zero_pct", "std", "p01", "p50", "p99"]
    df = df.merge(audit[audit_cols], on="feature_id", how="left")

    # Quick tail-explosion ratio: ~0.21 fpr a normal distribution; >> 1 flags extreme > p99 spikes
    tail_span = (df["p99"] - df["p01"]).replace(0.0, np.nan)
    df["std_to_span"] = df["std"] / tail_span

    # sort by bucket, then strongest |Rank ICIR| inside each bucket
    df = (
        df.assign(_abs_ricir=df["rank_icir"].abs())
        .sort_values(["bucket", "_abs_ricir"], ascending=[True, False])
        .drop(columns="_abs_ricir")
    )

    out_csv = OUT_DIR / "01_feature_triage_h10.csv"
    df.to_csv(out_csv, index=False)

    print("=== TRIAGE COUNTS (46 STOCK-VARYING FEATURES, H=10 DISCOVERY) ===")
    print(df["bucket"].value_counts().sort_index().to_string())

    display_cols = [
        "feature_id", "name", "rank_ic_mean", "pearson_ic_mean", "amp_ratio",
        "rank_icir", "pearson_icir", "p01", "p50", "p99", "std_to_span",
    ]
    for bucket, group in df.groupby("bucket", sort=True):
        print(f"\n=== {bucket.upper()} ({len(group)} features) ===")
        print(group[display_cols].round(4).to_string(index=False))

    print(f"\nSaved full triage table -> {out_csv}")


if __name__ == "__main__":
    main()    








