"""Generate discovery-period IC/ICIR diagnostic figures and compact LaTeX cards.

Reads outputs produced by scripts/run_factor_ic.py under reports/factor_analysis/,
saves 350-DPI PNG figures under reports/factor_analysis/fig/, and writes a
compact two-column card LaTeX section to reports/factor_analysis/factor_ic_section.tex.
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

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports/factor_analysis"
FIG_DIR = REPORT_DIR / "fig"
TEX_PATH = REPORT_DIR / "factor_ic_section.tex"

DPI = 350
ROLLING_WINDOW = 60
TOP_K = 15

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
FEATURE_NOTES: dict[str, str] = {
    "F04": (
        "Opposite signs of Pearson IC and Rank IC signal an outlier effect "
        "(tail-dominated sign flip: extreme-mover reversal overriding "
        "broad-market continuation)."
    ),
}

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

    # Check the lowest y value occurring within the left portion of the x-axis.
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
    # Solve for new_ymin so (left_low - new_ymin) / (new_ymax - new_ymin) >= min_clearance.
    required_ymin = (left_low - min_clearance * new_ymax) / (1.0 - min_clearance)
    default_ymin = ymin - 0.08 * span
    ax.set_ylim(min(default_ymin, required_ymin), new_ymax)


def _format_date_axis(ax: plt.Axes) -> None:
    """Use crisp yearly ticks along the x-axis."""
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.margins(x=0.01)


def plot_single_feature(
    fid: str,
    dates: pd.DatetimeIndex,
    rank_s: pd.Series,
    pearson_s: pd.Series,
    row: pd.Series,
    out_path: Path,
) -> None:
    """Plot daily/rolling IC (top) and cumulative IC (bottom) with lower-left legends."""
    rank_roll = rank_s.rolling(ROLLING_WINDOW, min_periods=20).mean()
    pearson_roll = pearson_s.rolling(ROLLING_WINDOW, min_periods=20).mean()
    rank_cum = rank_s.fillna(0.0).cumsum()
    pearson_cum = pearson_s.fillna(0.0).cumsum()

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(5.4, 3.55), sharex=True, gridspec_kw={"hspace": 0.14}
    )

    # --- Top panel: Daily & 60-day rolling IC ---
    ax1.axhline(0.0, color="#64748B", linewidth=0.75, linestyle="--", zorder=1)
    ax1.plot(dates, rank_s, color="#1D4ED8", alpha=0.14, linewidth=0.55, zorder=2)
    ax1.plot(dates, pearson_s, color="#DC2626", alpha=0.12, linewidth=0.55, zorder=2)
    ax1.plot(
        dates, rank_roll, color="#1D4ED8", linewidth=1.35, zorder=4,
        label=f"{ROLLING_WINDOW}d Rank IC",
    )
    ax1.plot(
        dates, pearson_roll, color="#DC2626", linewidth=1.20, linestyle="-.", zorder=4,
        label=f"{ROLLING_WINDOW}d Pearson IC",
    )
    ax1.set_ylabel("Daily / Rolling IC", fontsize=8.0)
    ax1.tick_params(axis="both", labelsize=7.4)

    _pad_lower_left_space(
        ax1,
        [rank_s.to_numpy(), pearson_s.to_numpy(), rank_roll.to_numpy(), pearson_roll.to_numpy()],
        left_frac=0.58,
        min_clearance=0.25,
    )
    ax1.legend(
        loc="lower left",
        ncol=2,
        fontsize=6.8,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#CBD5E1",
        handlelength=1.4,
        columnspacing=0.9,
        borderpad=0.35,
    )

    # --- Bottom panel: Cumulative IC (with ICIR embedded in legend) ---
    ax2.axhline(0.0, color="#64748B", linewidth=0.75, linestyle="--", zorder=1)
    ax2.plot(
        dates, rank_cum, color="#1D4ED8", linewidth=1.45, zorder=4,
        label=f"Cum. Rank IC (ICIR = {row['rank_icir']:+.3f})",
    )
    ax2.plot(
        dates, pearson_cum, color="#DC2626", linewidth=1.30, linestyle="--", zorder=4,
        label=f"Cum. Pearson IC (ICIR = {row['pearson_icir']:+.3f})",
    )
    ax2.set_ylabel("Cumulative IC", fontsize=8.0)
    ax2.tick_params(axis="both", labelsize=7.4)

    _pad_lower_left_space(
        ax2,
        [rank_cum.to_numpy(), pearson_cum.to_numpy()],
        left_frac=0.55,
        min_clearance=0.30,
    )
    ax2.legend(
        loc="lower left",
        ncol=1,
        fontsize=6.8,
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
    rank_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot cumulative & rolling Rank IC across all 46 features with lower-left legends."""
    top_df = summary_df.head(TOP_K)
    top_ids = top_df["feature_id"].tolist()
    other_ids = [c for c in rank_df.columns if c not in top_ids]

    cum_df = rank_df.fillna(0.0).cumsum()
    roll_df = rank_df.rolling(ROLLING_WINDOW, min_periods=20).mean()

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10.2, 6.9), sharex=True, gridspec_kw={"hspace": 0.14}
    )

    # Background non-top features
    for fid in other_ids:
        ax1.plot(dates, cum_df[fid], color="#CBD5E1", linewidth=0.75, alpha=0.60, zorder=1)
        ax2.plot(dates, roll_df[fid], color="#CBD5E1", linewidth=0.65, alpha=0.45, zorder=1)

    # Highlighted top-15 features
    for color, (_, row) in zip(TOP15_COLORS, top_df.iterrows()):
        fid = row["feature_id"]
        lbl = f"{fid} ({row['rank_icir']:+.2f})"
        ax1.plot(dates, cum_df[fid], color=color, linewidth=1.45, zorder=3, label=lbl)
        ax2.plot(dates, roll_df[fid], color=color, linewidth=1.15, alpha=0.90, zorder=3)

    ax1.axhline(0.0, color="#64748B", linewidth=0.8, linestyle="--", zorder=2)
    ax2.axhline(0.0, color="#64748B", linewidth=0.8, linestyle="--", zorder=2)

    ax1.set_title(
        "Discovery-Period Cross-Sectional Rank IC Across All 46 Stock Features (2017–2022)",
        fontsize=11.0,
        pad=8,
    )
    ax1.set_ylabel("Cumulative Rank IC", fontsize=9.5)
    ax2.set_ylabel(f"{ROLLING_WINDOW}-Day Rolling Mean Rank IC", fontsize=9.5)
    ax1.tick_params(axis="both", labelsize=8.5)
    ax2.tick_params(axis="both", labelsize=8.5)

    # Ensure lower-left legend area has clear breathing room in both panels
    _pad_lower_left_space(
        ax1,
        [cum_df[c].to_numpy() for c in rank_df.columns],
        left_frac=0.52,
        min_clearance=0.34,
    )
    _pad_lower_left_space(
        ax2,
        [roll_df[c].to_numpy() for c in rank_df.columns],
        left_frac=0.42,
        min_clearance=0.22,
    )

    # Top-panel legend: Top 15 features + gray background indicator at lower left
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles1.append(Line2D([0], [0], color="#CBD5E1", lw=1.2, label="Other 31 features"))
    labels1.append("Other 31 features")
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
        title="Top 15 by |Rank ICIR|",
        title_fontsize=7.4,
    )

    # Bottom-panel compact legend at lower left
    handles2 = [
        Line2D([0], [0], color="#183446", lw=1.3, label="Top 15 features (same colors as top)"),
        Line2D([0], [0], color="#CBD5E1", lw=1.1, label="Other 31 features"),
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


def write_compact_latex(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Emit the compact two-column card LaTeX section matching the generated PNGs."""
    top15 = summary_df.head(TOP_K)
    ordered = summary_df.sort_values("feature_id").reset_index(drop=True)

    lines: list[str] = [
        "% Auto-generated by scripts/plot_factor_ic.py",
        "% Place the generated PNGs into your LaTeX project's ./fig/ folder.",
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
        r"                \includegraphics[width=\linewidth]{./fig/ic_#6.png}%",
        r"            \end{minipage}%",
        r"        }%",
        r"    \end{minipage}%",
        r"}",
        "",
        r"\section{Discovery-Period IC and ICIR Diagnostics (2017--2022)}",
        "",
        "This section documents the cross-sectional predictive behavior of the "
        f"{len(ordered)} stock-varying",
        "features over the frozen discovery split (2017--2022). Each daily observation measures",
        "the cross-sectional Pearson IC and Spearman Rank IC against the next-session",
        r"corporate-action-adjusted log return $y_{i,t} = r_{i,t+1}$.",
        "",
        r"\subsection{Overall Cross-Sectional Summary}",
        r"\begin{figure}[htbp]",
        r"    \centering",
        r"    \includegraphics[width=0.92\textwidth]{./fig/ic_overall_summary.png}",
        r"    \caption{Cumulative Rank IC (top) and "
        f"{ROLLING_WINDOW}-day rolling mean Rank IC (bottom) across all",
        f"    {len(ordered)} stock-varying features during 2017--2022. "
        f"The top {TOP_K} features ranked by "
        r"$|\mathrm{Rank\,ICIR}|$",
        f"    are highlighted in distinct colors; the remaining {len(ordered) - TOP_K} "
        r"features are shown in light gray.}",
        r"    \label{fig:ic_overall_summary}",
        r"\end{figure}",
        "",
        r"\begin{table}[htbp]",
        r"    \centering",
        rf"    \caption{{Top {TOP_K} stock-varying features ranked by $|\mathrm{{Rank\,ICIR}}|$ (Discovery 2017--2022).}}",
        r"    \label{tab:top15_ic_summary}",
        r"    \footnotesize",
        r"    \renewcommand{\arraystretch}{1.05}",
        r"    \begin{tabular}{llrrrr}",
        r"        \toprule",
        r"        \textbf{ID} & \textbf{Feature} & \textbf{Rank IC} & \textbf{Rank ICIR} & \textbf{Pearson IC} & \textbf{Pearson ICIR} \\",
        r"        \midrule",
    ]

    for _, row in top15.iterrows():
        lines.append(
            f"        {row['feature_id']} & {row['name']} & "
            f"{row['rank_ic_mean']:+.4f} & {row['rank_icir']:+.3f} & "
            f"{row['pearson_ic_mean']:+.4f} & {row['pearson_icir']:+.3f} \\\\"
        )

    lines.extend([
        r"        \bottomrule",
        r"    \end{tabular}",
        r"\end{table}",
        r"\clearpage",
        "",
        r"\subsection{Feature-by-Feature IC and Decay Diagnostics}",
        "",
        "Each card below bundles the feature's mathematical definition, discovery-period metrics",
        r"reported as \textbf{Mean IC (ICIR)} for both Spearman Rank IC and Pearson IC, and its",
        f"diagnostic plot over 2017--2022 (top panel: daily and {ROLLING_WINDOW}-day rolling IC; "
        "bottom panel:",
        "cumulative IC curves).",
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
            rank_str = f"${row['rank_ic_mean']:+.4f}$ (${row['rank_icir']:+.3f}$)"
            pearson_str = f"${row['pearson_ic_mean']:+.4f}$ (${row['pearson_icir']:+.3f}$)"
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

    summary_df = pd.read_csv(REPORT_DIR / "ic_summary_discovery.csv")
    rank_df = pd.read_parquet(REPORT_DIR / "daily_rank_ic_discovery.parquet")
    pearson_df = pd.read_parquet(REPORT_DIR / "daily_pearson_ic_discovery.parquet")

    dates = pd.to_datetime(rank_df.index.astype(str), format="%Y%m%d")

    print(f"Generating overall summary plot -> {FIG_DIR / 'ic_overall_summary.png'}")
    plot_overall_summary(dates, rank_df, summary_df, FIG_DIR / "ic_overall_summary.png")

    summary_by_id = summary_df.set_index("feature_id")
    for fid in sorted(rank_df.columns):
        plot_single_feature(
            fid=fid,
            dates=dates,
            rank_s=rank_df[fid],
            pearson_s=pearson_df[fid],
            row=summary_by_id.loc[fid],
            out_path=FIG_DIR / f"ic_{fid}.png",
        )
    print(f"Saved {len(rank_df.columns)} feature plots to {FIG_DIR}")

    write_compact_latex(summary_df, TEX_PATH)
    print(f"Wrote compact LaTeX section -> {TEX_PATH}")


if __name__ == "__main__":
    main()