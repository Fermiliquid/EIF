"""Reusable panel audit and cross-sectional IC / ICIR functions."""
from collections.abc import Sequence

import numpy as np 
import pandas as pd
from scipy.stats import rankdata
from tqdm import tqdm
from pathlib import Path

from eif.engine import ACTIVE_FEATURE_IDS
from eif.feature_registry import FeatureRegistry


# 11 features that take one common value across all stocks on a given date.
MARKET_COMMON_IDS = (
    "F45", "F46", "F47", "F48", "F49", "F50",
    "F51", "F53", "F54", "F55", "F56",
)


# 46 stock-varying features eligible for cross-sectional IC / ICIR analysis.

STOCK_FEATURE_IDS = tuple(fid for fid in ACTIVE_FEATURE_IDS if fid not in MARKET_COMMON_IDS)


def audit_panel(
        df: pd.DataFrame,
        feature_ids: Sequence[str] = ACTIVE_FEATURE_IDS
):
    """Audit keys, yearly coverage, market-feature constancy, and feature distributions."""
    feature_ids = list(feature_ids)
    expected_cols = ["date", "wind_code", *feature_ids]
    if list(df.columns) != expected_cols:
        raise ValueError("Unexpected column names or order in feature panel.")
    # the dataframe is 2 dimensional, hence two anys
    if df[["date", "wind_code"]].isna().any().any():
        raise ValueError("Found null values in (date, wind_code) keys.")

    if df.duplicated(["date", "wind_code"]).any():
        raise ValueError("Found duplicate (date, wind_code) keys.")

    # 1. Yearly coverage (integer division avoids to_datetime warnings)
    years = df["date"] // 10000
    yearly = df.groupby(years).agg(
        rows=("wind_code", "size"),
        sessions=("date", "nunique"),
        stocks=("wind_code", "nunique"),
    )
    yearly.index.name = "year"
    yearly["avg_stocks_per_day"] = (yearly["rows"] / yearly["sessions"]).round(1)

    # 2. Check that market-common features are constant across stocks on a given date.
    market_constancy = {}
    for fid in MARKET_COMMON_IDS:
        max_distinct = int(df.groupby("date")[fid].nunique(dropna=True).max())
        market_constancy[fid] = max_distinct
    # if max_distinct > 1, then the corresponding market feature is not consistent.

    # 3. Per-feature validity and distribution quantiles
    registry = FeatureRegistry()  # Include the meta data of features
    n_total = len(df)
    rows = []

    for fid in feature_ids:
        arr = df[fid].to_numpy(dtype=np.float64, copy=False)
        n_inf = int(np.isinf(arr).sum())
        finite = arr[np.isfinite(arr)]
        n_valid = len(finite)
        spec = registry.get(fid)

        if n_valid > 0:
            p01, p50, p99 = np.quantile(finite, [0.01, 0.50, 0.99])
            mean_val = float(finite.mean())
            std_val = float(finite.std(ddof=1)) if n_valid > 1 else np.nan
            zero_pct = 100.0 * float((finite == 0.0).mean())
        else: 
            p01 = p50 = p99 = mean_val = std_val = zero_pct = np.nan 

        rows.append({
            "feature_id": fid,
            "family": spec.family,
            "scope": "market" if fid in MARKET_COMMON_IDS else "stock",
            "name": spec.name,
            "coverage_pct": 100.0 * n_valid / n_total,
            "n_missing": n_total - n_valid,
            "n_inf": n_inf,
            "zero_pct": zero_pct,
            "mean": mean_val,
            "std": std_val,
            "p01": float(p01),
            "p50": float(p50),
            "p99": float(p99),
        })

    feature_audit = pd.DataFrame(rows)
    return yearly, feature_audit, market_constancy



def attach_next_session_return(
    df: pd.DataFrame,
    return_col: str = "F04",
) -> pd.DataFrame:
    """Attach exact next-calendar-session return without bridging suspensions.

    Adds `next_date` (int32, -1 on the final session) and `y_next` (float64)
    in-place-friendly fashion without copying the full 57-feature table.
    """   
    calendar = np.sort(df["date"].unique())
    # Build up the mapping from current day to next day
    next_date_map = dict(zip(calendar[:-1], calendar[1:]))

    keys = df[["date", "wind_code"]].copy()
    keys["next_date"] = keys["date"].map(next_date_map).fillna(-1).astype(np.int32)

    next_ret = df[["date", "wind_code", return_col]].rename(
        columns = {"date": "next_date", return_col: "y_next"}
    )
    # by renaming date -> next_date, the merge will use the mapping below 

    matched = keys.merge(
        next_ret,
        on=["next_date", "wind_code"],
        how="left",
        sort=False,
        validate="one_to_one"
    )

    df["next_date"] = matched["next_date"].to_numpy(dtype=np.int32)
    df["y_next"] = matched["y_next"].to_numpy(dtype=np.float64)

    # returned dateframe includes the date, wind_code, next_date, y_next
    return df


def attach_forward_return(
    df: pd.DataFrame,
    horizon: int = 10,
    return_col: str = "F04",
    target_col: str | None = None,
    target_data_col: str = "target_date"
) -> pd.DataFrame:
    """Attach exact H-session forward cumulative log return on the exchange calendar.

    Computes y_t^(H) = sum_{h=1..H} F04_{t+h} using a compact (T x N_stocks) grid.
    If any session in (t, t+H] is missing, suspended, or has a NaN/Inf return
    (e.g., invalid corporate-action segment break), the forward return is NaN.
    Preserves the exact row order of `df` without copying the full feature table.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")

    if target_col is None:
        target_col = f"y_fwd_{horizon}d"

    if len(df) == 0:
        df[target_data_col] = np.array([], dtype=np.int32)
        df[target_col] = np.array([], dtype=np.float64)
        return df 

    # 1. Build integer coordinates on the exchange trading calendar and ticker axis
    calendar = np.sort(df["date"].unique())
    n_dates = len(calendar)
    date_idx = np.searchsorted(calendar, df["date"].to_numpy())
    
    # This construct the mapping between wind_code to an integer number
    stock_idx, uniques = pd.factorize(df["wind_code"], sort=False)
    if (stock_idx < 0).any():
        raise ValueError("Found null values in wind_code")
    n_stocks = len(uniques)

    # 2. Place finite daily log returns onto the (T, N_stocks) calendar grid (~105 MB)
    raw_ret = df[return_col].to_numpy(dtype=np.float64, copy=False)
    ret_grid = np.full((n_dates, n_stocks), np.nan, dtype=np.float64)
    # np.where(condition, value_if_true, value_if_false)
    ret_grid[date_idx, stock_idx] = np.where(np.isfinite(raw_ret), raw_ret, np.nan)

    # 3. Sum H consecutive future calendar sessions; any NaN propagates automatically
    fwd_grid = np.full((n_dates, n_stocks), np.nan, dtype=np.float64)
    target_dates = np.full(n_dates, -1, dtype=np.int32)

    if n_dates > horizon:
        acc = ret_grid[1: n_dates - horizon + 1].copy()
        for h in range(2, horizon + 1):
            acc += ret_grid[h: n_dates - horizon + h]
        fwd_grid[: n_dates - horizon] = acc
        target_dates[: n_dates - horizon] = calendar[horizon:]

    # 4. Map back to df's exact original row order
    df[target_data_col] = target_dates[date_idx]
    df[target_col] = fwd_grid[date_idx, stock_idx]
    return df


def slice_date_split(
  df: pd.DataFrame,
  start_date: int,
  end_date: int,      
  target_date_col: str = "target_date",
) -> pd.DataFrame:
    """Slice panel to [start_date, end_date] ensuring H-day targets do not cross end_date.""" 
    mask = (
        (df["date"] >= start_date)
        & (df["date"] <= end_date)
        & (df[target_date_col] > 0)  # the next day of last day is -1 
        & (df[target_date_col] <= end_date)
    )   
    return df.loc[mask]  # mask is the condition



def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    dx = x - x.mean()
    dy = y - y.mean()
    denom = float(np.sqrt(np.dot(dx, dx) * np.dot(dy, dy)))
    if denom == 0.0:
        return np.nan
    return float(np.dot(dx, dy) / denom)



def compute_daily_ic(
    df: pd.DataFrame,
    feature_ids: Sequence[str] = STOCK_FEATURE_IDS,
    target_col: str = "y_next",
    min_stocks: int = 30,
    show_progress: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute daily cross-sectional Pearson IC, Spearman Rank IC, and valid pair counts for all input features."""
    feature_ids = list(feature_ids)
    n_features = len(feature_ids)

    dates = []
    pearson_rows = []
    rank_rows = []
    count_rows = []
    
    groups = df.groupby("date", sort=True)
    iterator = tqdm(groups, total=df["date"].nunique(), desc="Daily IC") if show_progress else groups
    # the iterator contains (date as group key 20180102, day: the dataframe that contains all stock at that day)
    for date, day in iterator:
        y_all = day[target_col].to_numpy(dtype=np.float64, copy=False)
        y_ok = np.isfinite(y_all)

        # Pearson for n features at fixed day
        p_vals = np.full(n_features, np.nan, dtype=np.float64)
        # rank Pearson for n features at fixed day
        r_vals = np.full(n_features, np.nan, dtype=np.float64)
        # count how many stock in that day for each feature
        c_vals = np.zeros(n_features, dtype=np.int32)    

        for idx, fid in enumerate(feature_ids):
            # contain the cross-sectional feature data 
            x_all = day[fid].to_numpy(dtype=np.float64, copy=False)
            mask = y_ok & np.isfinite(x_all)
            n = int(mask.sum())
            c_vals[idx] = n
            
            if n < min_stocks:
                continue

            x = x_all[mask]
            y = y_all[mask]

            rx = rankdata(x, method="average")
            ry = rankdata(y, method="average")

            p_vals[idx] = _pearson(x, y)
            r_vals[idx] = _pearson(rx, ry)

        # Different rows are different days
        dates.append(int(date))
        pearson_rows.append(p_vals)
        rank_rows.append(r_vals)
        count_rows.append(c_vals)

    date_index = pd.Index(dates, name="date") 
    pearson_df = pd.DataFrame(pearson_rows, index=date_index, columns=feature_ids)
    rank_df = pd.DataFrame(rank_rows, index=date_index, columns=feature_ids)
    count_df = pd.DataFrame(count_rows, index=date_index, columns=feature_ids)
    return pearson_df, rank_df, count_df


def summarize_ic(
    pearson_df: pd.DataFrame,
    rank_df: pd.DataFrame,
    count_df: pd.DataFrame,
    horizon: int = 1,
) -> pd.DataFrame:
    """Summarize daily Pearson and Rank IC series into mean, std, ICIR, and hit rate, including non-overlapping H-day ICIR for H > 1"""
    registry = FeatureRegistry()
    rows = []

    def _icir(series: pd.Series) -> float:
        if len(series) <= 1:
            return np.nan
        std = float(series.std(ddof=1))
        return float(series.mean() / std if std > 0 else np.nan)


    for fid in rank_df.columns: 
        spec = registry.get(fid)  # return the feature object with meta data
        p = pearson_df[fid].dropna()
        r = rank_df[fid].dropna()
        valid_counts = count_df.loc[r.index, fid]

        p_mean = float(p.mean()) if len(p) else np.nan
        p_std = float(p.std(ddof=1)) if len(p) > 1 else np.nan
        p_icir = _icir(p) 

        r_mean = float(r.mean()) if len(r) else np.nan 
        r_std = float(r.std(ddof=1)) if len(r) > 1 else np.nan 
        r_icir = _icir(r)


        # Non-overlapping every-H-th-day subsample avoids inflated sqrt(252) annualization
        r_nonoverlap = r.iloc[::horizon]
        p_nonoverlap = p.iloc[::horizon]
        r_icir_nonoverlap = _icir(r_nonoverlap)
        p_icir_nonoverlap = _icir(p_nonoverlap)
        ann_factor = np.sqrt(252.0 / horizon)


        rows.append({
            "feature_id": fid,
            "family": spec.family,
            "name": spec.name,
            "horizon": horizon,
            "valid_days": len(r),
            "avg_stocks": float(valid_counts.mean()) if len(valid_counts) else np.nan,
            "rank_ic_mean": r_mean,
            "rank_ic_std": r_std,
            "rank_icir_daily": r_icir,
            "rank_icir_nonoverlap": r_icir_nonoverlap,
            "rank_icir_ann": r_icir_nonoverlap * ann_factor,
            "rank_pos_pct": 100.0 * float((r > 0).mean()) if len(r) else np.nan,
            "pearson_ic_mean": p_mean,
            "pearson_ic_std": p_std,
            "pearson_icir_daily": p_icir,
            "pearson_icir_nonoverlap": p_icir_nonoverlap,
            "pearson_icir_ann": p_icir_nonoverlap * ann_factor,
            "pearson_pos_pct": 100.0 * float((p > 0).mean()) if len(p) else np.nan,
        })

    # Contains the meta data and summary of different features' ic and icir
    # the daily ic is not included
    summary = pd.DataFrame(rows)
    return summary.sort_values("rank_icir_daily", key=np.abs, ascending=False).reset_index(drop=True)





def summarize_ic_by_year(ic_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute yearly mean IC and yearly daily ICIR (features x years)."""
    years = ic_df.index // 10000
    grouped = ic_df.groupby(years)
    yearly_mean = grouped.mean().T
    yearly_std = grouped.std(ddof=1).T
    yearly_icir = yearly_mean / yearly_std
    return yearly_mean, yearly_icir





