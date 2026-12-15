"""
Step 2 of outlier diagnostics: Pinpoint the exact stock-days driving the
Pearson IC vs. Rank IC gap on the 15 anomalous H=10 discovery features.

Reads:
  - reports/factor_analysis/h10/outlier_diagnostics/01_feature_triage_h10.csv
  - data/features/v1/features_all.parquet (strictly 20170101..20221231)

Writes:
  - reports/factor_analysis/h10/outlier_diagnostics/02_high_leverage_stock_days_h10.csv

Usage:
    PYTHONPATH=src python scripts/03_analysis/diagnose_02_leverage.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata


# ---------------------------------------------------------------------------
# 1. Paths & Discovery Split Settings (Strictly 2017-2022, H=10 Non-Overlapping)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
PARQUET_PATH = ROOT / "data/features/v1/features_all.parquet"
OUT_DIR = ROOT / "reports/factor_analysis/h10/outlier_diagnostics"
TRIAGE_CSV = OUT_DIR / "01_feature_triage_h10.csv"

DISCOVERY_START = 20170101
DISCOVERY_END = 20221231
HORIZON = 10
TOP_DATES_PER_FEATURE = 5   # Inspect the 5 highest-gap dates per anomalous feature
TOP_STOCKS_PER_DATE = 2     # Extract the 2 highest-leverage stocks on each date


# ---------------------------------------------------------------------------
# 2. Small, Self-Contained Helper Functions
# ---------------------------------------------------------------------------
def build_y_fwd_no_bridge(df: pd.DataFrame, horizon: int = 10) -> np.ndarray:
    """
    Build exact H-session cumulative log return from F04 without bridging
    suspensions. Because df is pre-sliced to <= 20221231, the final H sessions
    automatically become NaN (exact split embargo).
    """
    calendar = np.sort(df["date"].unique())
    date_to_pos = {d: i for i, d in enumerate(calendar)}

    codes = df["wind_code"].to_numpy()
    pos = df["date"].map(date_to_pos).to_numpy()
    r = df["F04"].to_numpy(dtype=np.float64)
    n = len(df)

    y_fwd = np.zeros(n, dtype=np.float64)
    valid = np.ones(n, dtype=bool)

    for h in range(1, horizon + 1):
        # Row k+h must be the SAME stock at the EXACT calendar step pos[k] + h
        same_next = np.zeros(n, dtype=bool)
        same_next[:-h] = (codes[h:] == codes[:-h]) & (pos[h:] == pos[:-h] + h)

        r_h = np.full(n, np.nan, dtype=np.float64)
        r_h[:-h] = r[h:]

        valid &= same_next & np.isfinite(r_h)
        y_fwd += np.where(valid, r_h, 0.0)

    y_fwd[~valid] = np.nan
    return y_fwd


def add_ashare_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tag three common untradable A-share events using only existing panel columns:
      - is_early_ipo: first appears after Jan 2017 AND within first 30 sessions
      - is_one_word_limit: intraday range F13 ~ 0 AND |F04| >= 4.5% (locked board)
      - is_extreme_1d_jump: |F04| > 0.22 (uncapped IPO debut, post-halt jump, or bug)
    """
    first_date = df.groupby("wind_code")["date"].transform("min")
    listing_age = df.groupby("wind_code").cumcount() + 1

    df["listing_age"] = listing_age
    df["is_early_ipo"] = (first_date > 20170120) & (listing_age <= 30)
    df["is_one_word_limit"] = (df["F13"].abs() < 1e-4) & (df["F04"].abs() >= 0.045)
    df["is_extreme_1d_jump"] = df["F04"].abs() > 0.22
    return df


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    dx = x - x.mean()
    dy = y - y.mean()
    denom = float(np.sqrt(np.dot(dx, dx) * np.dot(dy, dy)))
    return float(np.dot(dx, dy) / denom) if denom > 0.0 else np.nan


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    return pearson_corr(rankdata(x, method="average"), rankdata(y, method="average"))


# ---------------------------------------------------------------------------
# 3. Main Workflow
# ---------------------------------------------------------------------------
def main() -> None:
    # Step A: Read the 15 anomalous feature IDs from Step 1
    triage = pd.read_csv(TRIAGE_CSV)
    anomalous = triage.loc[triage["bucket"] != "4_well_behaved", ["feature_id", "bucket"]]
    anom_ids = anomalous["feature_id"].tolist()
    bucket_map = dict(zip(anomalous["feature_id"], anomalous["bucket"]))
    print(f"Loaded {len(anom_ids)} anomalous features from {TRIAGE_CSV.name}: {anom_ids}")

    # Step B: Load ONLY needed columns from Parquet (saves RAM & runs fast)
    base_cols = ["date", "wind_code", "F01", "F02", "F04", "F13"]
    load_cols = list(dict.fromkeys(base_cols + anom_ids))
    print(f"Reading {len(load_cols)} columns from {PARQUET_PATH.name} ...")
    df = pd.read_parquet(PARQUET_PATH, columns=load_cols)

    # Strictly slice to 2017-2022 discovery before building y_fwd_10d
    df = df[(df["date"] >= DISCOVERY_START) & (df["date"] <= DISCOVERY_END)].copy()
    df = df.sort_values(["wind_code", "date"], kind="mergesort").reset_index(drop=True)

    df["y_fwd_10d"] = build_y_fwd_no_bridge(df, horizon=HORIZON)
    df = add_ashare_flags(df)

    # Subsample the exact 145 non-overlapping H=10 evaluation dates (phase 0)
    valid_dates = np.sort(df.loc[df["y_fwd_10d"].notna(), "date"].unique())
    eval_dates = valid_dates[0::HORIZON]
    print(f"Non-overlapping H={HORIZON} discovery periods: N = {len(eval_dates)} "
          f"({eval_dates[0]} -> {eval_dates[-1]})")

    sub = df[df["date"].isin(eval_dates)].copy()
    day_groups = {int(d): g for d, g in sub.groupby("date", sort=True)}

    # Step C: For each anomalous feature, extract the top culprit stock-days
    rows = []
    for fid in anom_ids:
        # 1. Rank the 145 dates by |Pearson IC - Rank IC|
        date_gaps = []
        for d, day in day_groups.items():
            x = day[fid].to_numpy(dtype=np.float64)
            y = day["y_fwd_10d"].to_numpy(dtype=np.float64)
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 30:
                continue
            pic = pearson_corr(x[ok], y[ok])
            ric = spearman_corr(x[ok], y[ok])
            if np.isfinite(pic) and np.isfinite(ric):
                date_gaps.append((d, pic, ric, abs(pic - ric)))

        date_gaps.sort(key=lambda t: t[3], reverse=True)

        # 2. On the worst dates, pick the stocks pushing Pearson away from Rank IC
        for d, pic, ric, gap in date_gaps[:TOP_DATES_PER_FEATURE]:
            day = day_groups[d].dropna(subset=[fid, "y_fwd_10d"]).copy()
            zx = (day[fid] - day[fid].mean()) / day[fid].std(ddof=0)
            zy = (day["y_fwd_10d"] - day["y_fwd_10d"].mean()) / day["y_fwd_10d"].std(ddof=0)
            day["zx"] = zx
            day["zy"] = zy
            day["leverage_contrib"] = (zx * zy) / len(day)

            # Direction of distortion: +1 if Pearson > Rank, -1 if Pearson < Rank
            direction = 1.0 if (pic > ric) else -1.0
            culprits = day.assign(_pull=day["leverage_contrib"] * direction).nlargest(
                TOP_STOCKS_PER_DATE, "_pull"
            )

            for _, r in culprits.iterrows():
                rows.append({
                    "feature_id": fid,
                    "bucket": bucket_map[fid],
                    "date": d,
                    "wind_code": r["wind_code"],
                    "pearson_ic_day": round(pic, 4),
                    "rank_ic_day": round(ric, 4),
                    "feature_val": round(float(r[fid]), 5),
                    "y_fwd_10d": round(float(r["y_fwd_10d"]), 4),
                    "zx": round(float(r["zx"]), 2),
                    "zy": round(float(r["zy"]), 2),
                    "leverage_contrib": round(float(r["leverage_contrib"]), 4),
                    "F04_1d_ret": round(float(r["F04"]), 4) if pd.notna(r["F04"]) else np.nan,
                    "F13_range": round(float(r["F13"]), 5) if pd.notna(r["F13"]) else np.nan,
                    "listing_age": int(r["listing_age"]),
                    "is_early_ipo": bool(r["is_early_ipo"]),
                    "is_one_word_limit": bool(r["is_one_word_limit"]),
                    "is_extreme_1d_jump": bool(r["is_extreme_1d_jump"]),
                })

    out_df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "02_high_leverage_stock_days_h10.csv"
    out_df.to_csv(out_csv, index=False)

    # Step D: Print compact per-feature forensic summary
    summary = out_df.groupby(["bucket", "feature_id"], as_index=False).agg(
        n_culprits=("wind_code", "size"),
        mean_abs_zx=("zx", lambda s: s.abs().mean()),
        mean_abs_zy=("zy", lambda s: s.abs().mean()),
        max_abs_contrib=("leverage_contrib", lambda s: s.abs().max()),
        pct_early_ipo=("is_early_ipo", lambda s: 100.0 * s.mean()),
        pct_one_word_limit=("is_one_word_limit", lambda s: 100.0 * s.mean()),
        pct_extreme_jump=("is_extreme_1d_jump", lambda s: 100.0 * s.mean()),
        earliest_date=("date", "min"),
        latest_date=("date", "max"),
    )

    print("\n=== FORENSIC SUMMARY OF TOP 10 CULPRIT STOCK-DAYS PER FEATURE ===")
    print(summary.round(3).to_string(index=False))

    print("\n=== SAMPLE WORST STOCK-DAYS (F01, F02, F04, F26, F35) ===")
    sample = out_df[out_df["feature_id"].isin(["F01", "F02", "F04", "F26", "F35"])]
    show_cols = [
        "feature_id", "date", "wind_code", "pearson_ic_day", "rank_ic_day",
        "zx", "zy", "leverage_contrib", "y_fwd_10d", "listing_age",
        "is_early_ipo", "is_one_word_limit",
    ]
    print(sample[show_cols].head(25).to_string(index=False))
    print(f"\nSaved full culprit table -> {out_csv}")


if __name__ == "__main__":
    main()