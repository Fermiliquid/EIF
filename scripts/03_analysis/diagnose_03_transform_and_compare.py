"""
Step 3 of outlier diagnostics: Apply cleaning & transformations on H=10 discovery
data (2017-2022, N=145 non-overlapping periods) and compare corrected IC / ICIR
against the raw baseline.

Writes under reports/factor_analysis/h10/outlier_diagnostics/:
  - 03_transform_comparison_h10.csv
  - 03_before_vs_after_icir_h10.png

Usage:
    PYTHONPATH=src python scripts/03_analysis/diagnose_03_transform_and_compare.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata


# ---------------------------------------------------------------------------
# 1. Paths & Configuration
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
PARQUET_PATH = ROOT / "data/features/v1/features_all.parquet"
OUT_DIR = ROOT / "reports/factor_analysis/h10/outlier_diagnostics"
TRIAGE_CSV = OUT_DIR / "01_feature_triage_h10.csv"

DISCOVERY_START = 20170101
DISCOVERY_END = 20221231
HORIZON = 10
MIN_STOCKS = 30
MAD_K = 5.0
FALLBACK_Q = 0.005

# Right-skewed non-negative ratios that benefit from scale-free log compression
# BEFORE symmetric MAD clipping (excludes already-logged F23/F24 & bounded [0,1] shares).
LOG_COMPRESS_IDS = {"F26", "F27", "F31", "F32", "F34", "F35", "F36"}

# Four textbook case-study features for cumulative before-vs-after curves
CASE_STUDY_IDS = ["F02", "F04", "F26", "F35"]


# ---------------------------------------------------------------------------
# 2. Target Construction & A-Share Untradable Mask
# ---------------------------------------------------------------------------
def build_y_fwd_no_bridge(df: pd.DataFrame, horizon: int = 10) -> np.ndarray:
    """Exact H-session cumulative log return from F04 without bridging suspensions."""
    calendar = np.sort(df["date"].unique())
    date_to_pos = {d: i for i, d in enumerate(calendar)}

    codes = df["wind_code"].to_numpy()
    pos = df["date"].map(date_to_pos).to_numpy()
    r = df["F04"].to_numpy(dtype=np.float64)
    n = len(df)

    y_fwd = np.zeros(n, dtype=np.float64)
    valid = np.ones(n, dtype=bool)

    for h in range(1, horizon + 1):
        same_next = np.zeros(n, dtype=bool)
        same_next[:-h] = (codes[h:] == codes[:-h]) & (pos[h:] == pos[:-h] + h)
        r_h = np.full(n, np.nan, dtype=np.float64)
        r_h[:-h] = r[h:]
        valid &= same_next & np.isfinite(r_h)
        y_fwd += np.where(valid, r_h, 0.0)

    y_fwd[~valid] = np.nan
    return y_fwd


def build_untradable_mask(df: pd.DataFrame) -> np.ndarray:
    """Flag early IPO (<30 sessions after Jan 2017) or one-word limit-locked sessions."""
    first_date = df.groupby("wind_code")["date"].transform("min")
    listing_age = df.groupby("wind_code").cumcount() + 1

    is_early_ipo = (first_date > 20170120) & (listing_age <= 30)
    is_one_word_limit = (df["F13"].abs() < 1e-4) & (df["F04"].abs() >= 0.045)
    return (is_early_ipo | is_one_word_limit).to_numpy(dtype=bool)


# ---------------------------------------------------------------------------
# 3. Simple Cross-Sectional Transforms & Correlations (1D NumPy Arrays)
# ---------------------------------------------------------------------------
def log_compress(arr: np.ndarray) -> np.ndarray:
    """Scale-free log1p(max(x, 0) / median_pos): works identically for 1e-4 and O(1) scales."""
    pos = arr[arr > 0.0]
    scale = float(np.median(pos)) if len(pos) > 0 else 1.0
    return np.log1p(np.maximum(arr, 0.0) / scale)


def clip_mad(arr: np.ndarray, k: float = MAD_K, fallback_q: float = FALLBACK_Q) -> np.ndarray:
    """Cross-sectional MAD clipping with automatic quantile fallback when MAD == 0."""
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    sigma = 1.4826 * mad
    if sigma < 1e-12:
        lo, hi = np.quantile(arr, [fallback_q, 1.0 - fallback_q])
        return np.clip(arr, lo, hi)
    return np.clip(arr, med - k * sigma, med + k * sigma)


def gauss_rank(arr: np.ndarray) -> np.ndarray:
    """Cross-sectional Rank-Gaussianization Phi^{-1}((rank - 0.5) / N)."""
    u = (rankdata(arr, method="average") - 0.5) / len(arr)
    return norm.ppf(u)


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    dx = x - x.mean()
    dy = y - y.mean()
    denom = float(np.sqrt(np.dot(dx, dx) * np.dot(dy, dy)))
    return float(np.dot(dx, dy) / denom) if denom > 0.0 else np.nan


def ic_stats(series: np.ndarray) -> tuple[float, float]:
    """Return (mean IC, per-10d-period ICIR) over finite periods."""
    v = series[np.isfinite(series)]
    if len(v) <= 1:
        return np.nan, np.nan
    mean = float(v.mean())
    std = float(v.std(ddof=1))
    return mean, (mean / std if std > 0.0 else np.nan)


# ---------------------------------------------------------------------------
# 4. Comparison Plot (Before vs. After)
# ---------------------------------------------------------------------------
def plot_before_vs_after(
    comp: pd.DataFrame,
    dates: pd.DatetimeIndex,
    daily_curves: dict[str, dict[str, np.ndarray]],
    out_path: Path,
) -> None:
    """2-row summary figure: ICIR bar chart (15 anomalous) + cumulative curves (4 cases)."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Cambria Math", "Cambria", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.5,
    })

    fig = plt.figure(figsize=(12.0, 8.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0], hspace=0.34, wspace=0.28)

    # --- Top row: 15 anomalous features Before vs After ICIR ---
    ax_top = fig.add_subplot(gs[0, :])
    anom = comp[comp["bucket"] != "4_well_behaved"].copy()
    x = np.arange(len(anom))
    w = 0.20

    ax_top.axhline(0.0, color="#475569", linewidth=0.8, linestyle="--")
    ax_top.bar(x - 1.5 * w, anom["raw_rank_icir"], width=w, color="#93C5FD", label="Raw Rank ICIR")
    ax_top.bar(x - 0.5 * w, anom["raw_pearson_icir"], width=w, color="#FCA5A5", label="Raw Pearson ICIR")
    ax_top.bar(x + 0.5 * w, anom["clean_x_rank_icir"], width=w, color="#1D4ED8", label="Cleaned Rank ICIR (Tradable)")
    ax_top.bar(x + 1.5 * w, anom["clean_x_pearson_icir"], width=w, color="#DC2626", label="Cleaned Pearson ICIR (Log+MAD5, Raw Y)")

    ax_top.set_xticks(x)
    ax_top.set_xticklabels(anom["feature_id"], fontsize=8.5)
    ax_top.set_ylabel("Non-Overlapping 10d ICIR", fontsize=9.5)
    ax_top.set_title(
        "15 Anomalous Features: Raw vs. Cleaned (Tradable Universe + Scale-Free Log + MAD k=5, Raw Y)",
        fontsize=10.5,
        pad=8,
    )
    ax_top.legend(loc="lower right", ncol=2, fontsize=8.0, frameon=True, facecolor="white")

    # --- Bottom row: Cumulative IC before vs after for 4 textbook cases ---
    for col_idx, fid in enumerate(CASE_STUDY_IDS):
        ax = fig.add_subplot(gs[1, col_idx])
        c = daily_curves[fid]
        ax.axhline(0.0, color="#64748B", linewidth=0.7, linestyle="--")
        ax.plot(dates, np.nancumsum(c["raw_rank"]), color="#93C5FD", lw=1.1, ls=":", label="Raw Rank")
        ax.plot(dates, np.nancumsum(c["raw_pearson"]), color="#FCA5A5", lw=1.2, ls="--", label="Raw Pearson")
        ax.plot(dates, np.nancumsum(c["clean_rank"]), color="#1D4ED8", lw=1.4, label="Clean Rank")
        ax.plot(dates, np.nancumsum(c["clean_pearson"]), color="#DC2626", lw=1.4, label="Clean Pearson")

        row = comp.set_index("feature_id").loc[fid]
        ax.set_title(f"{fid}: {row['name']}", fontsize=8.5)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.tick_params(labelsize=7.5)
        if col_idx == 0:
            ax.set_ylabel("Cumulative 10d IC", fontsize=9.0)
            ax.legend(loc="lower left", fontsize=6.8, frameon=True, facecolor="white")

    fig.savefig(out_path, dpi=350, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Main Workflow
# ---------------------------------------------------------------------------
def main() -> None:
    triage = pd.read_csv(TRIAGE_CSV)
    feature_ids = triage["feature_id"].tolist()
    meta_map = triage.set_index("feature_id")[["bucket", "name"]].to_dict("index")

    # Load only the 46 stock features + keys (strictly 2017-2022 discovery)
    load_cols = ["date", "wind_code", *feature_ids]
    print(f"Loading {len(load_cols)} columns from {PARQUET_PATH.name} ...")
    df = pd.read_parquet(PARQUET_PATH, columns=load_cols)
    df = df[(df["date"] >= DISCOVERY_START) & (df["date"] <= DISCOVERY_END)].copy()
    df = df.sort_values(["wind_code", "date"], kind="mergesort").reset_index(drop=True)

    df["y_fwd_10d"] = build_y_fwd_no_bridge(df, horizon=HORIZON)
    df["is_untradable"] = build_untradable_mask(df)

    # Slice immediately to the 145 non-overlapping H=10 dates -> huge speedup
    valid_dates = np.sort(df.loc[df["y_fwd_10d"].notna(), "date"].unique())
    eval_dates = valid_dates[0::HORIZON]
    sub = df[df["date"].isin(eval_dates)].copy()

    dropped_pct = 100.0 * float(sub["is_untradable"].mean())
    print(f"Non-overlapping H={HORIZON} periods: N = {len(eval_dates)} "
          f"({eval_dates[0]} -> {eval_dates[-1]})")
    print(f"Untradable entry mask (early IPO | one-word limit): {dropped_pct:.3f}% of rows")

    # Pre-split by date once so the 46-feature loop touches small contiguous arrays
    n_periods = len(eval_dates)
    n_feats = len(feature_ids)
    day_groups = [g for _, g in sub.groupby("date", sort=True)]

    # Storage: (n_periods, n_feats) for each metric
    raw_r = np.full((n_periods, n_feats), np.nan)
    raw_p = np.full((n_periods, n_feats), np.nan)
    tr_r = np.full((n_periods, n_feats), np.nan)
    tr_p = np.full((n_periods, n_feats), np.nan)
    cl_r = np.full((n_periods, n_feats), np.nan)
    cl_p = np.full((n_periods, n_feats), np.nan)
    gr_p = np.full((n_periods, n_feats), np.nan)
    xy_p = np.full((n_periods, n_feats), np.nan)

    for t_idx, day in enumerate(day_groups):
        y_all = day["y_fwd_10d"].to_numpy(dtype=np.float64, copy=False)
        y_ok = np.isfinite(y_all)
        tradable = ~day["is_untradable"].to_numpy(dtype=bool, copy=False)

        for f_idx, fid in enumerate(feature_ids):
            x_all = day[fid].to_numpy(dtype=np.float64, copy=False)

            # --- Stage 0: Raw Baseline (all valid pairs) ---
            m0 = y_ok & np.isfinite(x_all)
            if m0.sum() >= MIN_STOCKS:
                x0, y0 = x_all[m0], y_all[m0]
                raw_p[t_idx, f_idx] = pearson_corr(x0, y0)
                raw_r[t_idx, f_idx] = pearson_corr(
                    rankdata(x0, method="average"), rankdata(y0, method="average")
                )

            # --- Stages 1-4: Tradable Universe ---
            m1 = m0 & tradable
            if m1.sum() < MIN_STOCKS:
                continue

            xt = x_all[m1]
            yt = y_all[m1]
            ry_t = rankdata(yt, method="average")

            # Stage 1: Tradable universe only (raw X, raw Y)
            tr_p[t_idx, f_idx] = pearson_corr(xt, yt)
            tr_r[t_idx, f_idx] = pearson_corr(rankdata(xt, method="average"), ry_t)

            # Stage 2: Clean X (scale-free log for skewed ratios + MAD k=5), RAW Y
            xc = log_compress(xt) if fid in LOG_COMPRESS_IDS else xt
            xc = clip_mad(xc, k=MAD_K)
            cl_p[t_idx, f_idx] = pearson_corr(xc, yt)
            cl_r[t_idx, f_idx] = pearson_corr(rankdata(xc, method="average"), ry_t)

            # Stage 3: Gauss-Rank X (Ridge-ready), RAW Y
            xg = gauss_rank(xt)
            gr_p[t_idx, f_idx] = pearson_corr(xg, yt)

            # Stage 4: Clean X + Clipped Y (training-loss alignment check ONLY)
            yc = clip_mad(yt, k=MAD_K)
            xy_p[t_idx, f_idx] = pearson_corr(xc, yc)

    # Summarize all 46 features
    records = []
    daily_curves: dict[str, dict[str, np.ndarray]] = {}

    for f_idx, fid in enumerate(feature_ids):
        rr_m, rr_ir = ic_stats(raw_r[:, f_idx])
        rp_m, rp_ir = ic_stats(raw_p[:, f_idx])
        tr_m, tr_ir = ic_stats(tr_r[:, f_idx])
        tp_m, tp_ir = ic_stats(tr_p[:, f_idx])
        cr_m, cr_ir = ic_stats(cl_r[:, f_idx])
        cp_m, cp_ir = ic_stats(cl_p[:, f_idx])
        gp_m, gp_ir = ic_stats(gr_p[:, f_idx])
        xy_m, xy_ir = ic_stats(xy_p[:, f_idx])

        records.append({
            "feature_id": fid,
            "bucket": meta_map[fid]["bucket"],
            "name": meta_map[fid]["name"],
            "raw_rank_ic": rr_m,
            "raw_rank_icir": rr_ir,
            "raw_pearson_ic": rp_m,
            "raw_pearson_icir": rp_ir,
            "tradable_rank_icir": tr_ir,
            "tradable_pearson_icir": tp_ir,
            "clean_x_rank_ic": cr_m,
            "clean_x_rank_icir": cr_ir,
            "clean_x_pearson_ic": cp_m,
            "clean_x_pearson_icir": cp_ir,
            "gauss_x_pearson_ic": gp_m,
            "gauss_x_pearson_icir": gp_ir,
            "train_xy_pearson_ic": xy_m,
            "train_xy_pearson_icir": xy_ir,
        })

        if fid in CASE_STUDY_IDS:
            daily_curves[fid] = {
                "raw_rank": raw_r[:, f_idx],
                "raw_pearson": raw_p[:, f_idx],
                "clean_rank": cl_r[:, f_idx],
                "clean_pearson": cl_p[:, f_idx],
            }

    comp = pd.DataFrame(records)
    out_csv = OUT_DIR / "03_transform_comparison_h10.csv"
    comp.to_csv(out_csv, index=False)

    # Save before-vs-after comparison figure
    eval_dt = pd.to_datetime(pd.Series(eval_dates).astype(str), format="%Y%m%d")
    out_png = OUT_DIR / "03_before_vs_after_icir_h10.png"
    plot_before_vs_after(comp, pd.DatetimeIndex(eval_dt), daily_curves, out_png)

    # Print readable comparison tables
    show_cols = [
        "feature_id", "bucket",
        "raw_rank_icir", "raw_pearson_icir",
        "tradable_pearson_icir", "clean_x_pearson_icir",
        "gauss_x_pearson_icir", "train_xy_pearson_icir",
    ]
    print("\n=== 15 ANOMALOUS FEATURES: BEFORE vs. AFTER 10D ICIR ===")
    anom = comp[comp["bucket"] != "4_well_behaved"]
    print(anom[show_cols].round(3).to_string(index=False))

    print("\n=== TOP 15 OVERALL BY |CLEANED RANK ICIR| (ALL 46 FEATURES) ===")
    top15 = comp.reindex(comp["clean_x_rank_icir"].abs().sort_values(ascending=False).index).head(15)
    top_cols = [
        "feature_id", "name",
        "raw_rank_icir", "clean_x_rank_icir",
        "raw_pearson_icir", "clean_x_pearson_icir", "gauss_x_pearson_icir",
    ]
    print(top15[top_cols].round(3).to_string(index=False))

    print(f"\nSaved comparison table -> {out_csv}")
    print(f"Saved comparison plot  -> {out_png}")


if __name__ == "__main__":
    main()