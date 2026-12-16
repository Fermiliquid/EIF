
"""Build model-ready H=10 datasets for Ridge, LightGBM, and RAVEN."""

from dataclasses import asdict
from pathlib import Path
import json

import numpy as np
import pandas as pd

from eif.datasets.splits import assign_splits_and_targets
from eif.datasets.transforms import PanelPreprocessor, TransformConfig


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/features/v1/features_all.parquet"
OUTPUT = ROOT / "data/h10"

MODELS = ("raven", "ridge", "lgbm")

META_COLS = (
    "date",
    "wind_code",
    "split",
    "target_date",
    "y_fwd_10d",
    "is_tradable_entry",
    "is_valid_target",
    "is_eligible_sample",
)


def main():
    # 1. Load raw features and construct H=10 targets
    df = pd.read_parquet(SOURCE)
    df = assign_splits_and_targets(df, horizon=10)

    # 2. Prepare one dataset per model
    for model in MODELS:
        print(f"Preparing {model} ...")

        folder = OUTPUT / model / "v1"
        folder.mkdir(parents=True, exist_ok=True)

        # Fit on train and transform features
        prep = PanelPreprocessor(
            TransformConfig(model_family=model)
        ).fit(df)

        panel = prep.transform_features(df)

        # Keep identifiers, raw target, and eligibility flags
        for col in META_COLS:
            panel[col] = df[col]

        # Cleaned target exists on eligible train rows only
        panel["y_train"] = prep.make_train_target(df)

        # Basic checks
        train = (df["split"] == "train") & df["is_eligible_sample"]
        assert np.isfinite(panel.loc[train, "y_train"]).all()
        assert panel.loc[~train, "y_train"].isna().all()
        assert len(panel) == len(df)

        # Save cleaned panel and fitted statistics
        panel.to_parquet(folder / "panel.parquet", index=False)
        prep.save_stats(folder / "market_stats.json")

        metadata = {
            "source": str(SOURCE.relative_to(ROOT)),
            "horizon": 10,
            "features": list(prep.stock_features + prep.market_features),
            "config": asdict(prep.config),
        }
        (folder / "metadata.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

        print(f"Saved {len(panel):,} rows -> {folder}")

        del panel, prep


if __name__ == "__main__":
    main()
