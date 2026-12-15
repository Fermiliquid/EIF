"""Generate non-overlapping H-day discovery IC/ICIR summaries, figures, and LaTeX cards.

Reads daily IC parquet outputs produced by scripts/run_factor_ic.py under
reports/factor_analysis/h{HORIZON}/, subsamples strictly non-overlapping H-session
periods (every H-th trading day), saves non-overlapping CSV summaries and 350-DPI
PNG figures under reports/factor_analysis/h{HORIZON}/fig/, and writes a compact
two-column LaTeX card section to reports/factor_analysis/h{HORIZON}/factor_ic_section.tex.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Safe for headless Linux servers

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


def find_project_root(start: Path) -> Path:
    """Locate repo root by searching upward for pyproject.toml."""
    for parent in (start, *start.parents):
        if (parent / "pyproject.toml").exists():
            return parent
    return start.parents[1]


HORIZON = 10
OFFSET = 0  # Starting phase in [0, HORIZON - 1] for non-overlapping subsampling
ROLLING_PERIODS = 12  # 12 non-overlapping 10-day periods = 120 trading days (~6 months)
MIN_ROLLING_PERIODS = 4
TOP_K = 15
DPI = 350

ROOT = find_project_root(Path(__file__).resolve().parent)
REPORT_DIR = ROOT / f"reports/factor_analysis/h{HORIZON}"
FIG_DIR = REPORT_DIR / "fig"
TEX_PATH = REPORT_DIR / "factor_ic_section.tex"

# Folder path emitted inside \includegraphics in the generated LaTeX file.
# Change to "./fig" if you replace your local ./fig/ directory directly.
LATEX_FIG_PREFIX = f"./fig/h{HORIZON}"

# Mathematical definitions for the 46 stock-varying features.
FEATURE_FORMULAS: dict[str, str] = {
    "F01": r"$\log(O_{i,t}^{\mathrm{adj}} / C_{i,t-1}^{\mathrm{adj}})$",
    "F02": r"$\log(H_{i,t}^{\mathrm{adj}} / C_{i,t-1}^{\mathrm{adj}})$",
    "F03": r"$\log(L_{i,t}^{\mathrm{adj}} / C_{i,t-1}^{\mathrm{adj}})$",
    "F04": r"$r_{i,t} = \log(P_{i,t} / P_{i,t-1})$",
    "F05": r"$\log(C_{i,t}^{\mathrm{adj}} / O_{i,t}^{\mathrm{adj}})$",
    "F06": r"$|P_{i,t} - P_{i,t-20}| / \sum_{j=0}^{19}|P_{i,t-j} - P_{i,t-j-1}|$",
    "F07": r"$(2C_{i,t} - H_{i,t} - L_{i,t}) / (H_{i,t} - L_{i,t})$",
    "F08": r"$\operatorname{Mom}_{5}(i,t) = \log(P_{i,t} / P_{i,t-5})$",
    "F09": r"$\operatorname{Mom}_{20}(i,t) = \log(P_{i,t} / P_{i,t-20})$",
    "F10": r"$\operatorname{Mom}_{60}(i,t) = \log(P_{i,t} / P_{i,t-60})$",
    "F11": r"$\log\bigl(P_{i,t} / \operatorname{MA}_{20}(P)_{i,t}\bigr)$",
    "F12": r"$\log(C_{i,t} / \mathrm{VWAP}_{i,t})$",
    "F13": r"$\log(H_{i,t} / L_{i,t})$",
    "F14": r"$\operatorname{SD}_{5}(r)_{i,t}$",
    "F15": r"$\operatorname{SD}_{20}(r)_{i,t}$",
    "F16": r"$\sqrt{\sum_{k \in \mathcal{J}_{i,t}} u_{i,t,k}^2}$",
    "F17": r"$\sqrt{\sum_{k \in \mathcal{J}_{i,t}} u_{i,t,k}^2 \mathbf{1}\{u_{i,t,k} < 0\}}$",
    "F18": r"$\operatorname{SD}_{20}(g)_{i,t},\; g_{i,t}=\log(O_{i,t}^{\mathrm{adj}}/C_{i,t-1}^{\mathrm{adj}})$",
    "F19": r"$\sum_{k} u_{i,t,k}^2 \mathbf{1}\{u_{i,t,k} < 0\} / \sum_{k} u_{i,t,k}^2$",
    "F20": r"$\operatorname{Skew}_{60}(r)_{i,t}$",
    "F21": r"$\min_{t-19 \le s \le u \le t} \log(P_{i,u} / P_{i,s})$",
    "F22": r"$\operatorname{Corr}\bigl((r_{i,s})_{s=t-19}^{t-1}, (r_{i,s})_{s=t-18}^{t}\bigr)$",
    "F23": r"$\log(1 + V_{i,t})$",
    "F24": r"$\log(1 + A_{i,t})$",
    "F26": r"$V_{i,t} / \operatorname{MA}_{20}(V)_{i,t}$",
    "F27": r"$A_{i,t} / \operatorname{MA}_{20}(A)_{i,t}$",
    "F28": r"$A_{i,t}^{\mathrm{close30}} / A_{i,t}$",
    "F29": r"$\sum_{k} \Delta A_{i,t,k}\operatorname{sgn}(u_{i,t,k}) / \sum_{k} \Delta A_{i,t,k}$",
    "F31": r"$\langle q_k \rangle_{i,t}$",
    "F32": r"$Q_{0.90,i,t}^{\tau}(q)$",
    "F34": r"$\operatorname{SD}_{\tau,t}(D^{(5)}) / \langle D^{(5)} \rangle_{i,t}$",
    "F35": r"$\frac{1}{20}\sum_{j=0}^{19} |R_{i,t-j}| / (A_{i,t-j}/10^6)$",
    "F36": r"$\frac{1}{|\mathcal{E}_t|}\sum_{k \in \mathcal{E}_t} (D_{k+1}^{(5)} - D_k^{(5)})_+ / D_k^{(5)}$",
    "F37": r"$\bigl\langle \mathbf{1}\{q_k > q_{0.75,i,t-1}^{\mathrm{hist}}\} \bigr\rangle_{i,t}$",
    "F38": r"$\langle I_k^{(1)} \rangle_{i,t}$",
    "F39": r"$\langle I_k^{(5)} \rangle_{i,t}$",
    "F40": r"$\operatorname{Corr}_{k \in \mathcal{J}_{i,t}}(I_k^{(5)}, I_{k-1}^{(5)})$",
    "F41": r"$\bigl\langle \mathbf{1}\{I_k^{(5)} > 0\} \bigr\rangle_{\mathrm{close30}}$",
    "F42": r"$\bigl\langle (B_{1,k} + A_{1,k}) / \sum_{\ell=1}^{5}(B_{\ell,k} + A_{\ell,k}) \bigr\rangle_{i,t}$",
    "F43": r"$\bigl\langle (S_k^B - S_k^A) / (S_k^B + S_k^A) \bigr\rangle_{i,t}$",
    "F44": r"$\bigl\langle (P_k^{\mu} - m_k) / m_k \bigr\rangle_{i,t}$",
    "F57": r"$r_{i,t} - r_{M,t}$",
    "F58": r"$\operatorname{Mom}_{20}(i,t) - \sum_{j=0}^{19} r_{M,t-j}$",
    "F59": r"$\widehat{\beta}_{i,t}^{(60)} = \operatorname{Cov}_{60}(r_i, r_M) / \operatorname{Var}_{60}(r_M)$",
    "F60": r"$\operatorname{SD}_{60}(\widehat{\varepsilon}_i)_t$",
    "F63": r"$\operatorname{PRank}\bigl(\operatorname{Mom}_{20}(i,t);\, \mathcal{U}_t^{(63)}\bigr)$",
}

# Optional per-feature research notes preserved across LaTeX regenerations.
# Add H=10 notes after inspecting the generated summary (e.g. "F04": "...").
FEATURE_NOTES: dict[str, str] = {}

# 15 distinct high-contrast colors for the overall summary figure.
TOP15_COLORS = [
    "#183446", "#D62728", "#1F77B4", "#2CA02C", "#FF7F0E",
    "#9467BD", "#8C564B", "#E377C2", "#17BECF", "#BCBD22",
    "#008080", "#E6550D", "#636EFA", "#AB63FA", "#393B79",
]


def configure_style() -> None:
    """Configure Cambria Math if installed, falling back to STIX serif on Linux."""
    available = {f.name for f in font_manager.fontManager.ttflist}
    preferred = ["Cambria Math", "Cambria", "STIXGeneral", "DejaVu Serif"]
    chosen = next((name for name in preferred if name in available), "DejaVu Serif")

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [chosen, "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.7,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.5,
        "grid.linestyle": "-",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    })


def summarize_nonoverlap(
    pearson_no: pd.DataFrame,
    rank_no: pd.DataFrame,
    count_no: pd.DataFrame | None,
    meta_df: pd.DataFrame,
    horizon: int,
) -> pd.DataFrame:
    """Compute summary metrics strictly from the non-overlapping H-day IC series."""
    meta = meta_df.set_index("feature_id")
    ann_factor = float(np.sqrt(252.0 / horizon))
    rows = []

    for fid in rank_no.columns:
        r = rank_no[fid].dropna()
        p = pearson_no[fid].dropna()

        r_mean = float(r.mean()) if len(r) else np.nan
        r_std = float(r.std(ddof=1)) if len(r) > 1 else np.nan
        r_icir = r_mean / r_std if r_std and r_std > 0 else np.nan

        p_mean = float(p.mean()) if len(p) else np.nan
        p_std = float(p.std(ddof=1)) if len(p) > 1 else np.nan
        p_icir = p_mean / p_std if p_std and p_std > 0 else np.nan

        avg_stocks = (
            float(count_no.loc[r.index, fid].mean())
            if count_no is not None and len(r)
            else np.nan
        )

        rows.append({
            "feature_id": fid,
            "family": str(meta.loc[fid, "family"]) if fid in meta.index else "",
            "name": str(meta.loc[fid, "name"]) if fid in meta.index else fid,
            "horizon": horizon,
            "valid_periods": len(r),
            "avg_stocks": avg_stocks,
            "rank_ic_mean": r_mean,
            "rank_ic_std": r_std,
            "rank_icir": r_icir,                   # per-H-day non-overlapping ICIR
            "rank_icir_ann": r_icir * ann_factor,  # annualized ICIR = ICIR * sqrt(252/H)
            "rank_pos_pct": 100.0 * float((r > 0).mean()) if len(r) else np.nan,
            "pearson_ic_mean": p_mean,
            "pearson_ic_std": p_std,
            "pearson_icir": p_icir,
            "pearson_icir_ann": p_icir * ann_factor,
            "pearson_pos_pct": 100.0 * float((p > 0).mean()) if len(p) else np.nan,
        })

    summary = pd.DataFrame(rows)
    return summary.sort_values("rank_icir", key=np.abs, ascending=False).reset_index(drop=True)


def summarize_nonoverlap_by_year(ic_no: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute yearly non-overlapping mean IC and per-period ICIR (features x years)."""
    years = ic_no.index // 10000
    grouped = ic_no.groupby(years)
    yearly_mean = grouped.mean().T
    yearly_std = grouped.std(ddof=1).T
    yearly_icir = yearly_mean / yearly_std
    return yearly_mean, yearly_icir


def _fmt(val: float, spec: str) -> str:
    return "N/A" if not np.isfinite(val) else format(val, spec)


def _pad_lower_left_space(
    ax: plt.Axes,
    series_list: list[np.ndarray],
    left_frac: float = 0.45,
    min_clearance: float = 0.30,
    top_pad: float = 0.06,
) -> None:
    """Expand bottom y-limit only when plotted curves enter the lower-left legend zone."""
    all_vals = np.concatenate([s[np.isfinite(s)] for s in series_list if len(s)])
    if all_vals.size == 0:
        return

    ymin = float(np.min(all_vals))
    ymax = float(np.max(all_vals))
    span = max(ymax - ymin, 1e-6)

    left_mins = []
    for arr in series_list:
        cutoff = max(1, int(len(arr) * left_frac))
        left_finite = arr[:cutoff][np.isfinite(arr[:cutoff])]
        if left_finite.size > 0:
            left_mins.append(float(np.min(left_finite)))

    new_ymax = ymax + top_pad * span
    if not left_mins:
        ax.set_ylim(ymin - 0.10 * span, new_ymax)
        return

    left_low = min(left_mins)
    required_ymin = (left_low - min_clearance * new_ymax) / (1.0 - min_clearance)
    default_ymin = ymin - 0.08 * span
    ax.set_ylim(min(default_ymin, required_ymin), new_ymax)


def _format_date_axis(ax: plt.Axes) -> None:
    """Use crisp yearly ticks along the x-axis."""
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.margins(x=0.015)


def plot_single_feature(
    dates: pd.DatetimeIndex,
    rank_s: pd.Series,
    pearson_s: pd.Series,
    row: pd.Series,
    out_path: Path,
) -> None:
    """Plot non-overlapping H-day IC & rolling mean (top) and cumulative IC (bottom)."""
    rank_roll = rank_s.rolling(ROLLING_PERIODS, min_periods=MIN_ROLLING_PERIODS).mean()
    pearson_roll = pearson_s.rolling(ROLLING_PERIODS, min_periods=MIN_ROLLING_PERIODS).mean()
    rank_cum = rank_s.fillna(0.0).cumsum()
    pearson_cum = pearson_s.fillna(0.0).cumsum()
    roll_days = ROLLING_PERIODS * HORIZON

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(5.4, 3.55), sharex=True, gridspec_kw={"hspace": 0.14}
    )

    # --- Top panel: Non-overlapping H-day IC & rolling mean ---
    ax1.axhline(0.0, color="#64748B", linewidth=0.75, linestyle="--", zorder=1)
    ax1.plot(
        dates, rank_s, color="#1D4ED8", alpha=0.28, linewidth=0.65,
        marker="o", markersize=1.6, zorder=2,
    )
    ax1.plot(
        dates, pearson_s, color="#DC2626", alpha=0.22, linewidth=0.60,
        marker="s", markersize=1.4, zorder=2,
    )
    ax1.plot(
        dates, rank_roll, color="#1D4ED8", linewidth=1.40, zorder=4,
        label=f"{roll_days}d ({ROLLING_PERIODS}p) Rank IC",
    )
    ax1.plot(
        dates, pearson_roll, color="#DC2626", linewidth=1.25, linestyle="-.", zorder=4,
        label=f"{roll_days}d ({ROLLING_PERIODS}p) Pearson IC",
    )
    ax1.set_ylabel(f"{HORIZON}d Non-Overlap IC", fontsize=7.8)
    ax1.tick_params(axis="both", labelsize=7.4)

    _pad_lower_left_space(
        ax1,
        [rank_s.to_numpy(), pearson_s.to_numpy(), rank_roll.to_numpy(), pearson_roll.to_numpy()],
        left_frac=0.62,
        min_clearance=0.26,
    )
    ax1.legend(
        loc="lower left",
        ncol=2,
        fontsize=6.5,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#CBD5E1",
        handlelength=1.4,
        columnspacing=0.8,
        borderpad=0.32,
    )

    # --- Bottom panel: Cumulative non-overlapping IC (with ICIR in legend) ---
    ax2.axhline(0.0, color="#64748B", linewidth=0.75, linestyle="--", zorder=1)
    ax2.plot(
        dates, rank_cum, color="#1D4ED8", linewidth=1.45, zorder=4,
        label=f"Cum. Rank IC (ICIR = {_fmt(row['rank_icir'], '+.3f')})",
    )
    ax2.plot(
        dates, pearson_cum, color="#DC2626", linewidth=1.30, linestyle="--", zorder=4,
        label=f"Cum. Pearson IC (ICIR = {_fmt(row['pearson_icir'], '+.3f')})",
    )
    ax2.set_ylabel("Cum. Non-Overlap IC", fontsize=7.8)
    ax2.tick_params(axis="both", labelsize=7.4)

    _pad_lower_left_space(
        ax2,
        [rank_cum.to_numpy(), pearson_cum.to_numpy()],
        left_frac=0.58,
        min_clearance=0.30,
    )
    ax2.legend(
        loc="lower left",
        ncol=1,
        fontsize=6.7,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#CBD5E1",
        handlelength=1.4,
        borderpad=0.35,
    )

    _format_date_axis(ax2)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def plot_overall_summary(
    dates: pd.DatetimeIndex,
    rank_no: pd.DataFrame,
    summary_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot cumulative & rolling non-overlapping Rank IC across all 46 features."""
    top_df = summary_df.head(TOP_K)
    top_ids = top_df["feature_id"].tolist()
    other_ids = [c for c in rank_no.columns if c not in top_ids]

    cum_df = rank_no.fillna(0.0).cumsum()
    roll_df = rank_no.rolling(ROLLING_PERIODS, min_periods=MIN_ROLLING_PERIODS).mean()
    roll_days = ROLLING_PERIODS * HORIZON

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10.2, 6.9), sharex=True, gridspec_kw={"hspace": 0.14}
    )

    # Background non-top features
    for fid in other_ids:
        ax1.plot(dates, cum_df[fid], color="#CBD5E1", linewidth=0.75, alpha=0.60, zorder=1)
        ax2.plot(dates, roll_df[fid], color="#CBD5E1", linewidth=0.65, alpha=0.45, zorder=1)

    # Highlighted top-15 features ranked by |non-overlapping Rank ICIR|
    for color, (_, row) in zip(TOP15_COLORS, top_df.iterrows()):
        fid = row["feature_id"]
        lbl = f"{fid} ({_fmt(row['rank_icir'], '+.2f')})"
        ax1.plot(dates, cum_df[fid], color=color, linewidth=1.45, zorder=3, label=lbl)
        ax2.plot(dates, roll_df[fid], color=color, linewidth=1.15, alpha=0.90, zorder=3)

    ax1.axhline(0.0, color="#64748B", linewidth=0.8, linestyle="--", zorder=2)
    ax2.axhline(0.0, color="#64748B", linewidth=0.8, linestyle="--", zorder=2)

    ax1.set_title(
        f"Discovery Non-Overlapping {HORIZON}-Day Cross-Sectional Rank IC "
        f"(All {len(rank_no.columns)} Stock Features, 2017–2022, N={len(rank_no)} Periods)",
        fontsize=10.8,
        pad=8,
    )
    ax1.set_ylabel("Cumulative Non-Overlap Rank IC", fontsize=9.3)
    ax2.set_ylabel(f"{ROLLING_PERIODS}-Period ({roll_days}d) Rolling Mean Rank IC", fontsize=9.3)
    ax1.tick_params(axis="both", labelsize=8.5)
    ax2.tick_params(axis="both", labelsize=8.5)

    _pad_lower_left_space(
        ax1,
        [cum_df[c].to_numpy() for c in rank_no.columns],
        left_frac=0.52,
        min_clearance=0.34,
    )
    _pad_lower_left_space(
        ax2,
        [roll_df[c].to_numpy() for c in rank_no.columns],
        left_frac=0.42,
        min_clearance=0.22,
    )

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles1.append(
        Line2D([0], [0], color="#CBD5E1", lw=1.2, label=f"Other {len(other_ids)} features")
    )
    labels1.append(f"Other {len(other_ids)} features")
    ax1.legend(
        handles1,
        labels1,
        loc="lower left",
        ncol=3,
        fontsize=7.2,
        frameon=True,
        facecolor="white",
        framealpha=0.93,
        edgecolor="#CBD5E1",
        handlelength=1.4,
        columnspacing=0.9,
        borderpad=0.4,
        title=f"Top {TOP_K} by |Non-Overlap Rank ICIR ({HORIZON}d)|",
        title_fontsize=7.4,
    )

    handles2 = [
        Line2D([0], [0], color="#183446", lw=1.3, label=f"Top {TOP_K} features (same colors as top)"),
        Line2D([0], [0], color="#CBD5E1", lw=1.1, label=f"Other {len(other_ids)} features"),
    ]
    ax2.legend(
        handles=handles2,
        loc="lower left",
        ncol=2,
        fontsize=7.4,
        frameon=True,
        facecolor="white",
        framealpha=0.93,
        edgecolor="#CBD5E1",
        handlelength=1.5,
        columnspacing=1.0,
        borderpad=0.35,
    )

    _format_date_axis(ax2)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def write_compact_latex(
    summary_df: pd.DataFrame,
    n_periods: int,
    first_date: int,
    last_date: int,
    out_path: Path,
) -> None:
    """Emit the compact two-column card LaTeX section for non-overlapping H-day IC."""
    top15 = summary_df.head(TOP_K)
    ordered = summary_df.sort_values("feature_id").reset_index(drop=True)
    roll_days = ROLLING_PERIODS * HORIZON

    lines: list[str] = [
        "% Auto-generated by scripts/factor_ic_plotting_and_latex_generator.py",
        f"% Place the generated PNGs into your LaTeX project's {LATEX_FIG_PREFIX}/ folder.",
        r"\providecolor{ink}{HTML}{183446}",
        r"\providecolor{muted}{HTML}{526574}",
        "",
        "% Reusable bundled feature card:",
        "%   \\featureiccard[optional note]{ID: Name}{Formula}{Rank IC (ICIR)}{Pearson IC (ICIR)}{FileID}",
        r"\providecommand{\featureiccard}[6][]{%",
        r"    \begin{minipage}[t]{0.488\textwidth}%",
        r"        \vspace{0pt}%",
        r"        \setlength{\fboxsep}{4pt}%",
        r"        \setlength{\fboxrule}{0.4pt}%",
        r"        \fcolorbox{muted!45}{white}{%",
        r"            \begin{minipage}{\dimexpr\linewidth-2\fboxsep-2\fboxrule\relax}%",
        r"                \raggedright",
        r"                {\small\bfseries\color{ink}#2}\par\vspace{1.5pt}%",
        r"                {\scriptsize\textbf{Def:}\ #3}\par\vspace{1pt}%",
        r"                {\scriptsize\textbf{Rank:}\ #4 \enspace\textbar\enspace \textbf{Pearson:}\ #5}%",
        r"                \if\relax\detokenize{#1}\relax\else",
        r"                    \par\vspace{1.5pt}{\scriptsize\itshape\color{muted}#1}%",
        r"                \fi",
        r"                \par\vspace{3pt}%",
        r"                \centering",
        rf"                \includegraphics[width=\linewidth]{{{LATEX_FIG_PREFIX}/ic_#6.png}}%",
        r"            \end{minipage}%",
        r"        }%",
        r"    \end{minipage}%",
        r"}",
        "",
        rf"\section{{Discovery-Period Non-Overlapping {HORIZON}-Day IC and ICIR Diagnostics (2017--2022)}}",
        "",
        f"This section documents the cross-sectional predictive behavior of the {len(ordered)} stock-varying",
        "features over the frozen discovery split (2017--2022, with an automatic "
        f"{HORIZON}-session split embargo; evaluation dates {first_date}--{last_date}).",
        f"To avoid overlapping-return autocorrelation in ICIR and cumulative IC, daily cross-sectional",
        f"IC observations against the forward {HORIZON}-session cumulative log return",
        rf"$y_{{i,t}}^{{({HORIZON})}} = \sum_{{h=1}}^{{{HORIZON}}} r_{{i,t+h}}$ are subsampled every {HORIZON} trading sessions",
        f"($N = {n_periods}$ strictly non-overlapping periods, phase offset {OFFSET}).",
        rf"Reported ICIR values are per-{HORIZON}-day-period signal-to-noise ratios; annualized ICIR",
        rf"scales by $\sqrt{{252/{HORIZON}}}$.",
        "",
        r"\subsection{Overall Cross-Sectional Summary}",
        r"\begin{figure}[htbp]",
        r"    \centering",
        rf"    \includegraphics[width=0.92\textwidth]{{{LATEX_FIG_PREFIX}/ic_overall_summary.png}}",
        rf"    \caption{{Cumulative non-overlapping {HORIZON}-day Rank IC (top) and "
        rf"{ROLLING_PERIODS}-period ({roll_days}-trading-day) rolling mean Rank IC (bottom) across all",
        f"    {len(ordered)} stock-varying features during 2017--2022 ($N = {n_periods}$ periods). "
        f"The top {TOP_K} features ranked by "
        r"$|\mathrm{Rank\,ICIR}|$",
        f"    are highlighted in distinct colors; the remaining {len(ordered) - TOP_K} "
        r"features are shown in light gray.}",
        rf"    \label{{fig:ic_overall_summary_h{HORIZON}}}",
        r"\end{figure}",
        "",
        r"\begin{table}[htbp]",
        r"    \centering",
        rf"    \caption{{Top {TOP_K} stock-varying features ranked by non-overlapping $|\mathrm{{Rank\,ICIR}}|$ "
        rf"($H = {HORIZON}$, $N = {n_periods}$ periods, Discovery 2017--2022).}}",
        rf"    \label{{tab:top15_ic_summary_h{HORIZON}}}",
        r"    \footnotesize",
        r"    \renewcommand{\arraystretch}{1.05}",
        r"    \begin{tabular}{llrrrrr}",
        r"        \toprule",
        rf"        \textbf{{ID}} & \textbf{{Feature}} & \textbf{{Rank IC}} & \textbf{{Rank ICIR ({HORIZON}d)}} & "
        rf"\textbf{{Rank ICIR (Ann.)}} & \textbf{{Pearson IC}} & \textbf{{Pearson ICIR ({HORIZON}d)}} \\",
        r"        \midrule",
    ]

    for _, row in top15.iterrows():
        lines.append(
            f"        {row['feature_id']} & {row['name']} & "
            f"{_fmt(row['rank_ic_mean'], '+.4f')} & {_fmt(row['rank_icir'], '+.3f')} & "
            f"{_fmt(row['rank_icir_ann'], '+.2f')} & "
            f"{_fmt(row['pearson_ic_mean'], '+.4f')} & {_fmt(row['pearson_icir'], '+.3f')} \\\\"
        )

    lines.extend([
        r"        \bottomrule",
        r"    \end{tabular}",
        r"\end{table}",
        r"\clearpage",
        "",
        r"\subsection{Feature-by-Feature Non-Overlapping IC and Decay Diagnostics}",
        "",
        "Each card below bundles the feature's mathematical definition, non-overlapping discovery-period",
        rf"metrics reported as \textbf{{Mean IC ({HORIZON}d ICIR)}} for both Spearman Rank IC and Pearson IC,",
        f"and its diagnostic plot over 2017--2022 (top panel: non-overlapping {HORIZON}-day IC and "
        f"{ROLLING_PERIODS}-period [{roll_days}d] rolling mean; bottom panel: cumulative non-overlapping IC curves).",
        "",
        r"\medskip",
    ])

    for i in range(0, len(ordered), 2):
        pair = ordered.iloc[i : i + 2]
        lines.append(r"\noindent")
        card_calls = []
        for _, row in pair.iterrows():
            fid = str(row["feature_id"])
            formula = FEATURE_FORMULAS.get(fid, r"\text{N/A}")
            rank_str = f"${_fmt(row['rank_ic_mean'], '+.4f')}$ (${_fmt(row['rank_icir'], '+.3f')}$)"
            pearson_str = f"${_fmt(row['pearson_ic_mean'], '+.4f')}$ (${_fmt(row['pearson_icir'], '+.3f')}$)"
            note = FEATURE_NOTES.get(fid, "")
            opt = f"[{note}]" if note else ""
            card_calls.append(
                rf"\featureiccard{opt}{{{fid}: {row['name']}}}{{{formula}}}{{{rank_str}}}{{{pearson_str}}}{{{fid}}}"
            )
        if len(card_calls) == 2:
            lines.append(f"{card_calls[0]}\\hfill")
            lines.append(f"{card_calls[1]}\\par\\medskip")
        else:
            lines.append(f"{card_calls[0]}\\par\\medskip")
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()

    meta_df = pd.read_csv(REPORT_DIR / "ic_summary_discovery.csv")
    rank_daily = pd.read_parquet(REPORT_DIR / "daily_rank_ic_discovery.parquet").sort_index()
    pearson_daily = pd.read_parquet(REPORT_DIR / "daily_pearson_ic_discovery.parquet").sort_index()
    count_path = REPORT_DIR / "daily_pair_counts_discovery.parquet"
    count_daily = pd.read_parquet(count_path).sort_index() if count_path.exists() else None

    # Subsample strictly non-overlapping H-session periods
    rank_no = rank_daily.iloc[OFFSET::HORIZON]
    pearson_no = pearson_daily.iloc[OFFSET::HORIZON]
    count_no = count_daily.iloc[OFFSET::HORIZON] if count_daily is not None else None

    summary_no = summarize_nonoverlap(pearson_no, rank_no, count_no, meta_df, horizon=HORIZON)
    yearly_mean_no, yearly_icir_no = summarize_nonoverlap_by_year(rank_no)

    # Save non-overlapping CSV summaries
    summary_no.to_csv(REPORT_DIR / "ic_summary_nonoverlap_discovery.csv", index=False)
    yearly_mean_no.to_csv(REPORT_DIR / "yearly_rank_ic_mean_nonoverlap.csv")
    yearly_icir_no.to_csv(REPORT_DIR / "yearly_rank_icir_nonoverlap.csv")

    print(
        f"Non-overlapping H={HORIZON} sample (offset={OFFSET}): "
        f"{len(rank_no)} periods ({int(rank_no.index[0])} to {int(rank_no.index[-1])})"
    )
    print(f"\n=== TOP {TOP_K} STOCK FEATURES BY |NON-OVERLAP RANK ICIR| (H={HORIZON}) ===")
    cols = [
        "feature_id", "name", "valid_periods",
        "rank_ic_mean", "rank_icir", "rank_icir_ann", "rank_pos_pct",
        "pearson_ic_mean", "pearson_icir",
    ]
    print(summary_no[cols].head(TOP_K).to_string(index=False))

    print("\n=== YEARLY NON-OVERLAP RANK ICIR FOR TOP 10 FEATURES ===")
    top10 = summary_no["feature_id"].head(10).tolist()
    print(yearly_icir_no.loc[top10].round(3).to_string())

    # Generate 350-DPI figures from the non-overlapping series
    dates = pd.to_datetime(rank_no.index.astype(str), format="%Y%m%d")

    print(f"\nGenerating overall summary plot -> {FIG_DIR / 'ic_overall_summary.png'}")
    plot_overall_summary(dates, rank_no, summary_no, FIG_DIR / "ic_overall_summary.png")

    summary_by_id = summary_no.set_index("feature_id")
    for fid in sorted(rank_no.columns):
        plot_single_feature(
            dates=dates,
            rank_s=rank_no[fid],
            pearson_s=pearson_no[fid],
            row=summary_by_id.loc[fid],
            out_path=FIG_DIR / f"ic_{fid}.png",
        )
    print(f"Saved {len(rank_no.columns)} non-overlapping feature plots to {FIG_DIR}")

    write_compact_latex(
        summary_df=summary_no,
        n_periods=len(rank_no),
        first_date=int(rank_no.index[0]),
        last_date=int(rank_no.index[-1]),
        out_path=TEX_PATH,
    )
    print(f"Wrote compact LaTeX section -> {TEX_PATH}")


if __name__ == "__main__":
    main()