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
    mad_k: float = 5.0  #  +- 1.4826 * MAD
    fallback_q: float = 0.005  # Quantile clip [0.005, 0.995]
    market_clip_q: float = 0.005 
    z_clip: float = 5.0   # Hard cap to [-5, 5] 
    target_mad_k: float = 5.0   # cap for the training target y_fwd
    target_standardize: bool=False   # False: CS demean + MAD clip only; True: also divide by daily CS std



class PanelPreprocessor:

    def __init__(
            self, 
            config: TransformConfig | None = None,
            stock_features: tuple[str, ...] = STOCK_FEATURE_IDS,
            market_features: tuple[str, ...] = MARKET_COMMON_IDS,
        ) -> None:
        self.config = config or TransformConfig()
        self.stock_features = tuple(stock_features)
        self.market_features = tuple(market_features)
        self.market_stats: dict[str, dict[str, float]] = {}
        self.log_idx = np.array(
            [
                i for i, fid in enumerate(self.stock_features) if fid in LOG_COMPRESS_IDS
            ],
            dtype=np.int64,
        )



    def _transform_stock_day(
        self, 
        block: np.ndarray, 
        tr_mask: np.ndarray
    ) -> np.ndarray:
        cfg = self.config
        x = block.astype(np.float32, copy=True)
        ref_mask = tr_mask if tr_mask.sum() >= 2 else np.ones(len(x), dtype=bool)

        for j in self.log_idx:
            ref_values = x[ref_mask, j]

            postive = ref_values[
                np.isfinite(ref_values) & (ref_values > 0)
            ]
            scale = float(np.median(pos_val))








