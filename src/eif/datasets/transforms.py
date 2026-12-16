"""Leakage-free panel preprocessing for Ridge, LightGBM, and RAVEN."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from eif.analysis import MARKET_COMMON_IDS, STOCK_FEATURE_IDS

# Right-skewed non-negative ratios compressed before symmetric MAD clipping.
LOG_COMPRESS_IDS = ("F26", "F27", "F31", "F32", "F34", "F35", "F36")


@dataclass
class TransformConfig:
    model_family: Literal["ridge", "lgbm", "raven"] = "raven"
    mad_k: float = 5.0
    fallback_q: float = 0.005
    market_clip_q: float = 0.005
    z_clip: float = 5.0
    target_mad_k: float = 5.0
    target_standardize: bool = False  # False: CS demean + MAD clip; True: also CS Z-score


class PanelPreprocessor:
    """Apply validated outlier cleaning and model-specific scaling without data leakage."""

    def __init__(
        self,
        config: TransformConfig | None = None,
        stock_features: tuple[str, ...] = STOCK_FEATURE_IDS,
        market_features: tuple[str, ...] = MARKET_COMMON_IDS,
    ) -> None:
        self.config = config or TransformConfig()
        self.stock_features = tuple(stock_features)
        self.market_features = tuple(market_features)
        self.log_idx = np.array(
            [i for i, fid in enumerate(self.stock_features) if fid in LOG_COMPRESS_IDS],
            dtype=np.int64,
        )
        self.market_stats: dict[str, dict[str, float]] = {}

    def fit(
        self,
        df: pd.DataFrame,
        split_col: str = "split",
        train_name: str = "train",
    ) -> PanelPreprocessor:
        """Fit temporal bounds/mean/std for the 11 market features on unique train dates ONLY."""
        train_days = df.loc[
            df[split_col] == train_name, ["date", *self.market_features]
        ].drop_duplicates(subset=["date"])

        q = self.config.market_clip_q
        self.market_stats = {}
        for fid in self.market_features:
            vals = train_days[fid].to_numpy(dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            lo, hi = np.quantile(vals, [q, 1.0 - q])
            clipped = np.clip(vals, lo, hi)
            mu = float(clipped.mean())
            sd = float(clipped.std(ddof=0))
            self.market_stats[fid] = {
                "lo": float(lo),
                "hi": float(hi),
                "mean": mu,
                "std": sd if sd > 1e-12 else 1.0,
            }
        return self

    def save_stats(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.market_stats, indent=2), encoding="utf-8")

    def load_stats(self, path: Path) -> PanelPreprocessor:
        self.market_stats = json.loads(path.read_text(encoding="utf-8"))
        return self

    def _transform_stock_day(self, block: np.ndarray, tr_mask: np.ndarray) -> np.ndarray:
        """Transform one day's (N_day, 46) matrix; fit daily stats strictly on tradable rows."""
        cfg = self.config
        x = block.astype(np.float32, copy=True)
        ref_mask = tr_mask if tr_mask.sum() >= 2 else np.ones(len(x), dtype=bool)

        # 1. Scale-free log compression on the 7 skewed non-negative ratios
        if len(self.log_idx) > 0:
            sub_ref = x[ref_mask][:, self.log_idx]
            for j_pos, col_idx in enumerate(self.log_idx):
                pos_vals = sub_ref[:, j_pos]
                pos_vals = pos_vals[np.isfinite(pos_vals) & (pos_vals > 0.0)]
                scale = float(np.median(pos_vals)) if len(pos_vals) > 0 else 1.0
                col = x[:, col_idx]
                finite = np.isfinite(col)
                col[finite] = np.log1p(np.maximum(col[finite], 0.0) / scale)

        # 2. Cross-sectional MAD clip (with automatic quantile fallback when MAD == 0)
        ref = x[ref_mask]
        has_valid = np.any(np.isfinite(ref), axis=0)
        med = np.zeros(x.shape[1], dtype=np.float32)
        sigma = np.zeros(x.shape[1], dtype=np.float32)

        if np.any(has_valid):
            ref_v = ref[:, has_valid]
            m_v = np.nanmedian(ref_v, axis=0)
            mad_v = np.nanmedian(np.abs(ref_v - m_v), axis=0)
            med[has_valid] = m_v
            sigma[has_valid] = 1.4826 * mad_v

        lo = med - cfg.mad_k * sigma
        hi = med + cfg.mad_k * sigma

        need_q = has_valid & (~(sigma >= 1e-12))
        if np.any(need_q):
            lo[need_q] = np.nanquantile(ref[:, need_q], cfg.fallback_q, axis=0)
            hi[need_q] = np.nanquantile(ref[:, need_q], 1.0 - cfg.fallback_q, axis=0)

        if np.any(has_valid):
            x[:, has_valid] = np.clip(x[:, has_valid], lo[has_valid], hi[has_valid])

        # 3. Model-specific scaling & NaN handling (always impute AFTER scaling)
        if cfg.model_family == "lgbm":
            return x

        if cfg.model_family == "raven":
            ref_c = x[ref_mask]
            mu = np.zeros(x.shape[1], dtype=np.float32)
            sd = np.ones(x.shape[1], dtype=np.float32)
            if np.any(has_valid):
                mu[has_valid] = np.nanmean(ref_c[:, has_valid], axis=0)
                sd_v = np.nanstd(ref_c[:, has_valid], axis=0)
                sd[has_valid] = np.where(sd_v > 1e-12, sd_v, 1.0)
            x = np.clip((x - mu) / sd, -cfg.z_clip, cfg.z_clip)
            return np.nan_to_num(x, nan=0.0)

        if cfg.model_family == "ridge":
            out = np.zeros_like(x, dtype=np.float32)
            for j in range(x.shape[1]):
                col = x[:, j]
                tr_ok = ref_mask & np.isfinite(col)
                if tr_ok.sum() < 2:
                    continue
                r = rankdata(col[tr_ok], method="average")
                out[tr_ok, j] = np.clip(norm.ppf((r - 0.5) / len(r)), -cfg.z_clip, cfg.z_clip)

                # Project non-tradable rows onto the tradable empirical CDF (zero influence)
                non_tr_ok = (~ref_mask) & np.isfinite(col)
                if np.any(non_tr_ok):
                    ref_sorted = np.sort(col[tr_ok])
                    pos = np.searchsorted(ref_sorted, col[non_tr_ok], side="left")
                    u_nt = np.clip((pos + 0.5) / (len(ref_sorted) + 1.0), 1e-6, 1.0 - 1e-6)
                    out[non_tr_ok, j] = np.clip(norm.ppf(u_nt), -cfg.z_clip, cfg.z_clip)
            return out

        raise ValueError(f"Unknown model_family: {cfg.model_family!r}")

    def transform_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform all 57 features into a new float32 DataFrame (raw df untouched)."""
        if not self.market_stats:
            raise RuntimeError("Call fit() or load_stats() before transform_features().")

        dates = df["date"].to_numpy(dtype=np.int32)
        tr_mask = df["is_tradable_entry"].to_numpy(dtype=bool)
        stock_raw = df[list(self.stock_features)].to_numpy(dtype=np.float32, copy=False)

        # Fast path: features_all.parquet is already sorted by date -> zero sorting cost
        is_sorted = bool(np.all(dates[:-1] <= dates[1:])) if len(dates) > 1 else True
        if is_sorted:
            order = None
            d_ord, tr_ord, x_ord = dates, tr_mask, stock_raw
        else:
            order = np.argsort(dates, kind="mergesort")
            d_ord, tr_ord, x_ord = dates[order], tr_mask[order], stock_raw[order]

        bounds = np.flatnonzero(np.diff(d_ord)) + 1
        starts = np.concatenate(([0], bounds))
        ends = np.concatenate((bounds, [len(d_ord)]))

        stock_out = np.empty_like(x_ord, dtype=np.float32)
        for s, e in zip(starts, ends):
            stock_out[s:e] = self._transform_stock_day(x_ord[s:e], tr_ord[s:e])

        if order is not None:
            inv = np.empty_like(stock_out)
            inv[order] = stock_out
            stock_out = inv

        mkt_out = np.empty((len(df), len(self.market_features)), dtype=np.float32)
        for j, fid in enumerate(self.market_features):
            st = self.market_stats[fid]
            arr = df[fid].to_numpy(dtype=np.float32, copy=True)
            arr = np.clip(arr, st["lo"], st["hi"])
            if self.config.model_family != "lgbm":
                arr = np.clip(
                    (arr - st["mean"]) / st["std"], -self.config.z_clip, self.config.z_clip
                )
                arr = np.nan_to_num(arr, nan=0.0)
            mkt_out[:, j] = arr

        out_data = np.hstack([stock_out, mkt_out])
        return pd.DataFrame(
            out_data,
            index=df.index,
            columns=[*self.stock_features, *self.market_features],
        )

    def make_train_target(self, df: pd.DataFrame, target_col: str = "y_fwd_10d") -> np.ndarray:
        """Return CS-demeaned & MAD-clipped training target on eligible TRAIN rows only.

        Val, Test, and ineligible rows stay NaN. Raw target_col is NEVER modified.
        """
        y_raw = df[target_col].to_numpy(dtype=np.float64, copy=False)
        elig = (df["split"] == "train").to_numpy(dtype=bool) & df["is_eligible_sample"].to_numpy(
            dtype=bool
        )
        dates = df["date"].to_numpy(dtype=np.int32)

        y_train = np.full(len(df), np.nan, dtype=np.float32)
        idx_elig = np.flatnonzero(elig)
        if len(idx_elig) == 0:
            return y_train

        d_sub = dates[idx_elig]
        y_sub = y_raw[idx_elig]
        order = np.argsort(d_sub, kind="mergesort")
        d_ord, y_ord = d_sub[order], y_sub[order]

        bounds = np.flatnonzero(np.diff(d_ord)) + 1
        starts = np.concatenate(([0], bounds))
        ends = np.concatenate((bounds, [len(d_ord)]))

        out_ord = np.empty(len(d_ord), dtype=np.float32)
        k = self.config.target_mad_k
        for s, e in zip(starts, ends):
            v = y_ord[s:e]
            v_ex = v - v.mean()
            med = float(np.median(v_ex))
            sigma = 1.4826 * float(np.median(np.abs(v_ex - med)))
            if sigma >= 1e-12:
                v_c = np.clip(v_ex, med - k * sigma, med + k * sigma)
            else:
                lo, hi = np.quantile(v_ex, [0.005, 0.995])
                v_c = np.clip(v_ex, lo, hi)
            if self.config.target_standardize:
                sd = float(v_c.std(ddof=0))
                v_c = (v_c - v_c.mean()) / (sd if sd > 1e-12 else 1.0)
            out_ord[s:e] = v_c

        y_train[idx_elig[order]] = out_ord
        return y_train




