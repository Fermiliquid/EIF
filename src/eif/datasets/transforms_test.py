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
    target_standarize: bool=False   # False: CS demean + MAD clip only; True: also divide by daily CS std
