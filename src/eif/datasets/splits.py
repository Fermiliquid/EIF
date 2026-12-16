"""Chronological splits, exact no-bridge H-session targets, and causal tradability masks."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Frozen chronological split boundaries (YYYYMMDD, inclusive).
SPLIT_BOUNDS: dict[str, tuple[int, int]] = {
    "train": (20170101, 20221231),
    "val": (20230101, 20241231),
    "test": (20250101, 20261231),
}


def attach_forward_return(
    df: pd.DataFrame,
    horizon: int = 10,
    return_col: str = "F04",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact H-session cumulative log return without bridging suspensions.

    Order-invariant: places returns onto an exact (n_dates, n_stocks) grid.
    Returns (target_date: int32[N], y_fwd: float64[N]).
    """
    calendar, date_idx = np.unique(df["date"].to_numpy(dtype=np.int32), return_inverse=True)
    _, stock_idx = np.unique(df["wind_code"].to_numpy(), return_inverse=True)
    n_dates = len(calendar)
    n_stocks = int(stock_idx.max()) + 1 if len(df) > 0 else 0

    ret_grid = np.full((n_dates, n_stocks), np.nan, dtype=np.float64)
    ret_grid[date_idx, stock_idx] = df[return_col].to_numpy(dtype=np.float64, copy=False)

    fwd_grid = np.full((n_dates, n_stocks), np.nan, dtype=np.float64)
    if n_dates > horizon:
        acc = np.zeros((n_dates - horizon, n_stocks), dtype=np.float64)
        for h in range(1, horizon + 1):
            acc += ret_grid[h : n_dates - horizon + h]
        fwd_grid[: n_dates - horizon] = acc

    y_fwd = fwd_grid[date_idx, stock_idx]
    # -1 represent no target date (the end of calendar without enough H sessions)
    t_date_map = np.full(n_dates, -1, dtype=np.int32)
    if n_dates > horizon:
        t_date_map[: n_dates - horizon] = calendar[horizon:]
    target_date = t_date_map[date_idx]
    return target_date, y_fwd


def compute_tradable_entry_mask(
    df: pd.DataFrame,
    ipo_warmup_days: int = 30,
    ipo_start_cutoff: int = 20170120,
) -> np.ndarray:
    """Build causal day-t tradable entry mask using only information observable <= day t.

    Excludes:
      1. Inactive / zero-volume / invalid-OHLC sessions (non-finite F04)
      2. Early IPOs (first appearance after ipo_start_cutoff AND listing_age <= ipo_warmup_days)
      3. One-word limit-locked boards (|F13| < 1e-4 AND |F04| >= 0.045)
    """
    n = len(df)
    if n == 0:
        return np.array([], dtype=bool)

    dates = df["date"].to_numpy(dtype=np.int32)
    _, stock_idx = np.unique(df["wind_code"].to_numpy(), return_inverse=True)

    # Sort only lightweight integer keys so the input DataFrame is never reordered
    order = np.lexsort((dates, stock_idx))
    s_sorted = stock_idx[order]
    d_sorted = dates[order]

    is_new_stock = np.empty(n, dtype=bool)
    is_new_stock[0] = True
    is_new_stock[1:] = s_sorted[1:] != s_sorted[:-1]
    seg_starts = np.flatnonzero(is_new_stock)
    seg_lengths = np.diff(np.append(seg_starts, n))

    first_date_sorted = np.repeat(d_sorted[seg_starts], seg_lengths)
    listing_age_sorted = np.arange(n, dtype=np.int32) - np.repeat(seg_starts, seg_lengths) + 1

    first_date = np.empty(n, dtype=np.int32)
    listing_age = np.empty(n, dtype=np.int32)
    first_date[order] = first_date_sorted
    listing_age[order] = listing_age_sorted

    f04 = df["F04"].to_numpy(dtype=np.float64, copy=False)
    f13 = df["F13"].to_numpy(dtype=np.float64, copy=False)

    is_active = np.isfinite(f04)
    is_early_ipo = (first_date > ipo_start_cutoff) & (listing_age <= ipo_warmup_days)
    is_one_word_limit = (np.abs(f13) < 1e-4) & (np.abs(f04) >= 0.045)
    return is_active & (~is_early_ipo) & (~is_one_word_limit)


def assign_splits_and_targets(
    df: pd.DataFrame,
    horizon: int = 10,
    split_bounds: dict[str, tuple[int, int]] = SPLIT_BOUNDS,
    ipo_warmup_days: int = 30,
    ipo_start_cutoff: int = 20170120,
) -> pd.DataFrame:
    """Attach split label, exact embargoed H-day target, and tradable mask in-place."""
    target_date, y_fwd = attach_forward_return(df, horizon=horizon)
    is_tradable = compute_tradable_entry_mask(
        df, ipo_warmup_days=ipo_warmup_days, ipo_start_cutoff=ipo_start_cutoff
    )

    dates = df["date"].to_numpy(dtype=np.int32)
    split = np.full(len(df), "none", dtype=object)
    split_end = np.full(len(df), -1, dtype=np.int32)

    for name, (d_start, d_end) in split_bounds.items():
        mask = (dates >= d_start) & (dates <= d_end)
        split[mask] = name
        split_end[mask] = d_end

    # Strict embargo: target window [t+1..t+H] must finish inside the same split
    is_valid_target = (target_date > 0) & (target_date <= split_end) & np.isfinite(y_fwd)
    is_eligible_sample = is_tradable & is_valid_target

    df["split"] = pd.Categorical(split, categories=[*split_bounds.keys(), "none"])
    df["target_date"] = target_date
    df[f"y_fwd_{horizon}d"] = y_fwd
    df["is_tradable_entry"] = is_tradable
    df["is_valid_target"] = is_valid_target
    df["is_eligible_sample"] = is_eligible_sample
    return df


def get_split_mask(
    df: pd.DataFrame,
    split_name: str,
    eligible_only: bool = True,
) -> np.ndarray:
    """Return boolean row mask for a given split ('train', 'val', or 'test')."""
    mask = (df["split"] == split_name).to_numpy(dtype=bool)
    if eligible_only:
        mask = mask & df["is_eligible_sample"].to_numpy(dtype=bool)
    return mask




