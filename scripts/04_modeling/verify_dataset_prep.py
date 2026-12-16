"""Verify split boundaries, H=10 embargo, tradable mask, and preprocessing on the full panel."""
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from eif.datasets.splits import assign_splits_and_targets, get_split_mask
from eif.datasets.transforms import PanelPreprocessor, TransformConfig

ROOT = Path(__file__).resolve().parents[2]
PARQUET_PATH = ROOT / "data/features/v1/features_all.parquet"
STATS_OUT = ROOT / "artifacts/prep_check/market_stats_train.json"


def main() -> None:
    t0 = perf_counter()
    print(f"Loading {PARQUET_PATH} ...")
    df = pd.read_parquet(PARQUET_PATH)
    print(f"Loaded {len(df):,} rows in {perf_counter() - t0:.1f}s")

    # 1. Attach splits, exact no-bridge H=10 target, embargo, and tradable mask
    t1 = perf_counter()
    df = assign_splits_and_targets(df, horizon=10)
    print(f"\nSplits & targets attached in {perf_counter() - t1:.1f}s")

    print("\n=== SPLIT & EMBARGO SUMMARY (H=10) ===")
    for name in ("train", "val", "test"):
        all_m = get_split_mask(df, name, eligible_only=False)
        elig_m = get_split_mask(df, name, eligible_only=True)
        sub_all = df.loc[all_m]
        sub_elig = df.loc[elig_m]
        print(
            f"{name:5s} | rows={len(sub_all):9,} | eligible={len(sub_elig):9,} "
            f"({100.0 * len(sub_elig) / max(len(sub_all), 1):5.2f}%) "
            f"| anchor={sub_elig['date'].min()}..{sub_elig['date'].max()} "
            f"| max_target_date={sub_elig['target_date'].max()}"
        )

    # 2. Fit strictly on train, transform all 57 features (RAVEN config as full stress test)
    t2 = perf_counter()
    prep = PanelPreprocessor(TransformConfig(model_family="raven")).fit(df)
    prep.save_stats(STATS_OUT)
    X_clean = prep.transform_features(df)
    y_train = prep.make_train_target(df, target_col="y_fwd_10d")
    print(f"\nFit + transform (57 features, float32) finished in {perf_counter() - t2:.1f}s")

    # 3. Hard invariants
    arr = X_clean.to_numpy(copy=False)
    assert np.isfinite(arr).all(), "Found NaN or Inf in transformed RAVEN features!"
    assert float(np.abs(arr).max()) <= 5.0001, "Feature exceeded [-5, 5] bound!"
    assert np.isnan(y_train[df["split"] != "train"]).all(), "y_train leaked outside train!"

    tr_y_raw = df.loc[get_split_mask(df, "train"), "y_fwd_10d"]
    tr_y_cln = y_train[get_split_mask(df, "train")]
    print("\n=== SANITY CHECKS PASSED ===")
    print(f"X_clean shape : {X_clean.shape}, dtype={arr.dtype}, min={arr.min():.2f}, max={arr.max():.2f}")
    print(f"Train y_raw   : mean={tr_y_raw.mean():+.5f}, std={tr_y_raw.std():.5f}, p01/p99={tr_y_raw.quantile(0.01):+.4f}/{tr_y_raw.quantile(0.99):+.4f}")
    print(f"Train y_train : mean={tr_y_cln.mean():+.5f}, std={tr_y_cln.std():.5f}, min/max={tr_y_cln.min():+.4f}/{tr_y_cln.max():+.4f}")
    print(f"Saved train-only market stats -> {STATS_OUT}")


if __name__ == "__main__":
    main()