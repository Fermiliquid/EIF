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

    feature_audit = pd.Dataframe(rows)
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


def slice_date_split(
  df: pd.DataFrame,
  start_date: int,
  end_date: int,      
) -> pd.DataFrame:
    """Slice panel to [start_date, end_date] ensuring targets do not cross end_date.""" 
    mask = (
        df["date"] >= start_date
        & (df["date"] <= end_date)
        & (df["next_date"] > 0)  # the next day of last day is -1 
        & (df["next_date"] < end_date)
    )   
    return df.loc[mask]  # mask is the condition



def _pearson(x: np.array, y: np.array) -> float:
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
    show_prograss: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute daily cross-sectional Pearson IC, Spearman Rank IC, and valid pair counts."""
    feature_ids = list(feature_ids)
    n_features = len(feature_ids)

    dates = []
    pearson_rows = []
    rank_rows = []
    count_rows = []
    
    groups = df.groupby("date", sort=True)
    iterator = tqdm(groups, total=df["date"].nunique(), desc="Daily IC") if show_prograss else groups
    # the iterator contains (date as group key 20180102, day: the dataframe that contains all stock at that day)
    for date, day in iterator:
        y_all = day[target_col].to_numpy(dtype=np.float64, copy=False)
        y_ok = np.isfinite(y_all)

        # Peason for n features at fixed day
        p_vals = np.full(n_features, np.nan, dtype=np.float64)
        # rank Peason for n features at fixed day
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


"""if __name__ == "__main__":

    ROOT = Path(__file__).resolve().parents[2]
    path_data = ROOT / "data/features/v1/features_all.parquet"

    data = pd.read_parquet(path_data)


    y_next = attach_next_session_return(data)
    cols = ["date", "wind_code", "F04", "next_date", "y_next"]
    y_next = y_next[cols]
    y_next = y_next[y_next["date"] > 20170103]
    print(y_next.info())

    print(y_next.head(20))
    print(y_next.tail(20))"""

if __name__ == "__main__":
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    ROOT = Path(__file__).resolve().parents[2]
    path_data = ROOT / "data/features/v1/features_all.parquet"

    data = pd.read_parquet(path_data)
    data = attach_next_session_return(data)
    data = data[(data["date"] > 20170103) & (data["next_date"] > 0)]

    # 1. Compute daily cross-sectional Rank IC across all stock-varying features
    _, rank_df, count_df = compute_daily_ic(
        data,
        feature_ids=STOCK_FEATURE_IDS,
        target_col="y_next",
        min_stocks=30,
        show_prograss=True,
    )

    # 2. Quick console summary ranked by |ICIR|
    registry = FeatureRegistry()
    mean_ic = rank_df.mean()
    std_ic = rank_df.std(ddof=1)
    icir = mean_ic / std_ic
    summary = pd.DataFrame({
        "name": [registry.get(fid).name for fid in rank_df.columns],
        "mean_rank_ic": mean_ic,
        "std_rank_ic": std_ic,
        "icir": icir,
        "win_rate": (rank_df > 0).mean(),
        "avg_stocks": count_df.mean(),
    }).sort_values("icir", key=np.abs, ascending=False)

    print("\n=== Top 12 Features by |Rank ICIR| ===")
    print(summary.head(12).to_string(float_format=lambda x: f"{x:+.4f}"))

    # 3. Configure Cambria Math typography & publication-grade aesthetics
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Cambria Math", "Cambria", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Cambria Math",
        "mathtext.it": "Cambria Math:italic",
        "mathtext.bf": "Cambria Math:bold",
        "axes.unicode_minus": False,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
    })

    dates = pd.to_datetime(rank_df.index.astype(str), format="%Y%m%d")
    cum_ic = rank_df.fillna(0.0).cumsum()
    roll_ic = rank_df.rolling(window=60, min_periods=20).mean()

    # Highlight top 5 positive and top 3 negative ICIR features; render all 46 curves
    top_pos = icir.nlargest(5).index.tolist()
    top_neg = icir.nsmallest(3).index.tolist()
    featured_ids = top_pos + top_neg

    palette = [
        "#0B4F6C",  # Deep Navy
        "#1B998B",  # Jade Teal
        "#2E86AB",  # Steel Blue
        "#4EA8DE",  # Cerulean
        "#3A7D44",  # Forest Green
        "#B2182B",  # Crimson
        "#D95F02",  # Burnt Orange
        "#7570B3",  # Muted Indigo
    ]
    color_map = dict(zip(featured_ids, palette))

    fig, (ax1, ax2) = plt.subplots(
        2, 1,
        figsize=(14.5, 9.8),
        sharex=True,
        gridspec_kw={"height_ratios": [1.3, 1.0], "hspace": 0.22},
        facecolor="white",
    )

    for ax in (ax1, ax2):
        ax.set_facecolor("#FCFCFD")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, which="major", linestyle="--", linewidth=0.6, color="#D8DEE4", alpha=0.8)
        ax.axhline(0.0, color="#2B2D42", linestyle=":", linewidth=1.0, zorder=2)

    # --- Panel A: Cumulative Rank IC curve for every feature ---
    for fid in rank_df.columns:
        if fid not in color_map:
            ax1.plot(
                dates, cum_ic[fid],
                color="#8D99AE", alpha=0.28, linewidth=0.85, zorder=1
            )

    end_positions = []
    for fid in featured_ids:
        c = color_map[fid]
        label = f"{fid} ({registry.get(fid).name[:18]}) | ICIR={icir[fid]:+.2f}"
        ax1.plot(
            dates, cum_ic[fid],
            color=c, alpha=0.95, linewidth=1.9, label=label, zorder=4
        )
        ax1.scatter(dates[-1], cum_ic[fid].iloc[-1], color=c, s=18, zorder=5)
        end_positions.append((cum_ic[fid].iloc[-1], fid, c))

    # Direct right-margin labels with minimum vertical spacing to avoid overlap
    end_positions.sort(key=lambda item: item[0])
    y_span = cum_ic.max().max() - cum_ic.min().min()
    min_gap = max(y_span * 0.032, 0.15)
    adjusted_y = []
    for y_val, _, _ in end_positions:
        if adjusted_y and y_val - adjusted_y[-1] < min_gap:
            y_val = adjusted_y[-1] + min_gap
        adjusted_y.append(y_val)

    x_pad = dates[-1] + pd.Timedelta(days=18)
    for (orig_y, fid, c), text_y in zip(end_positions, adjusted_y):
        ax1.annotate(
            f"{fid} ({icir[fid]:+.2f})",
            xy=(dates[-1], orig_y),
            xytext=(x_pad, text_y),
            fontsize=8.5,
            fontweight="bold",
            color=c,
            va="center",
            arrowprops=dict(arrowstyle="-", color=c, lw=0.6, alpha=0.6),
            annotation_clip=False,
        )

    ax1.set_title(
        f"Cross-Sectional Feature Rank IC Across Time ($N = {len(rank_df.columns)}$ Stock Features)",
        fontsize=14.5, fontweight="bold", pad=14, color="#111111"
    )
    ax1.set_ylabel(r"Cumulative Rank $\mathrm{IC}$ ($\sum \mathrm{IC}_t$)", fontsize=11.5, color="#111111")
    ax1.legend(
        loc="upper left",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#E0E4E8",
        framealpha=0.92,
        fontsize=8.3,
        title="Highlighted Top / Bottom ICIR Curves (All 46 Features Plotted)",
        title_fontsize=8.8,
    )

    # --- Panel B: 60-Session Rolling Mean Rank IC curve for every feature ---
    q25 = roll_ic.quantile(0.25, axis=1)
    q75 = roll_ic.quantile(0.75, axis=1)
    ax2.fill_between(
        dates, q25, q75,
        color="#8D99AE", alpha=0.16, label="Cross-Feature IQR (25th–75th pct)", zorder=1
    )

    for fid in rank_df.columns:
        if fid not in color_map:
            ax2.plot(
                dates, roll_ic[fid],
                color="#8D99AE", alpha=0.22, linewidth=0.75, zorder=2
            )

    for fid in featured_ids:
        ax2.plot(
            dates, roll_ic[fid],
            color=color_map[fid], alpha=0.90, linewidth=1.45, zorder=4
        )

    ax2.set_ylabel(r"60-Day Rolling Mean $\mathrm{IC}$", fontsize=11.5, color="#111111")
    ax2.set_xlabel("Trading Date", fontsize=11.5, labelpad=8, color="#111111")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E0E4E8", fontsize=8.5)

    # Clean date ticks and right margin headroom for direct annotations
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[4, 7, 10]))
    ax1.set_xlim(dates[0], dates[-1] + pd.Timedelta(days=190))

    fig.subplots_adjust(left=0.065, right=0.90, top=0.93, bottom=0.07)

    out_path = ROOT / "reports/feature_ic_across_time.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nSaved 500-DPI IC curve figure to: {out_path}")


