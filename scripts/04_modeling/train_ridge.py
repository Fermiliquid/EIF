"""Train and validate the EIF Ridge baseline. """

from pathlib import Path
import joblib 
import numpy as np
import pandas as pd 
from time import perf_counter
from tqdm import tqdm 

from eif.analysis import STOCK_FEATURE_IDS, compute_daily_ic
from eif.models.ridge import fit_ridge


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/h10/ridge/v1/panel.parquet"
OUTPUT = ROOT / "artifacts/models/ridge_v1.joblib"


# ALPHAS = (0.001, 0.01, 0.1, 1.0)
ALPHAS = np.geomspace(1, 100, 30)

RANK_IC_TOL = 0.05

def main():
    start = perf_counter()

    features = list(STOCK_FEATURE_IDS)
    # 1. Loading only the columns needed by Ridge.
    columns = ["date", "split", "is_eligible_sample", "y_train", "y_fwd_10d", *features]

    df = pd.read_parquet(DATA, columns=columns)

    # 2. Separate eligible training and validation rows.
    eligible = df["is_eligible_sample"]
    
    train = df.loc[eligible & (df["split"] == "train")]
    val = df.loc[eligible & (df["split"] == "val")]

    X_train = train[features].to_numpy()    # (T * U_t) * 46
    # y_train is ALREADY demeaned
    y_train = train["y_train"].to_numpy()   # (T * U_t)
    dates = train["date"].to_numpy()

    X_val = val[features].to_numpy()
    # y_val is NOT demeaned
    y_val = val["y_fwd_10d"].to_numpy()


    assert len(train) > 0 and len(val) > 0
    assert np.isfinite(X_train).all()
    assert np.isfinite(y_train).all()
    assert np.isfinite(X_val).all()
    assert np.isfinite(y_val).all()


    # 3. Fit each alpha and evaluate cross-sectional IC. 
    candidates = []


    for alpha in tqdm(ALPHAS, desc="Ridge validation"):
        model = fit_ridge(X_train, y_train, dates, alpha=alpha)

        prediction = model.predict(X_val)

        results = pd.DataFrame({
            "date": val["date"].to_numpy(),
            "prediction": prediction,
            "target": y_val,
        })

        ic, rank_ic, _ = compute_daily_ic(
            results,
            feature_ids=("prediction",),
            target_col="target",
            show_progress=False,
        )

        mean_ic = ic["prediction"].mean()
        mean_rank_ic = rank_ic["prediction"].mean()

        icir = mean_ic / ic["prediction"].std()
        rank_icir = mean_rank_ic / rank_ic["prediction"].std()

        # Cross-sectional MSE
        error = results["target"] - results["prediction"]
        error_cs = error - error.groupby(results["date"]).transform("mean")
        cs_mse = error_cs.pow(2).groupby(results["date"]).mean().mean()

        tqdm.write(
            f"alpha={alpha:.4g}  "
            f"IC={mean_ic:.4f}  ICIR={icir:.4f}  "
            f"RankIC={mean_rank_ic:.4f}  RankICIR={rank_icir:.4f}"
            f"CS_MSE={cs_mse:.8f}"
        )

        if np.isfinite(mean_rank_ic) and np.isfinite(cs_mse):
            candidates.append((alpha, mean_rank_ic, cs_mse, model))

        if not candidates:
            raise RuntimeError("No valid Ridge candidate obtained")

        max_rank_ic = max(c[1] for c in candidates)

        accepted = [
            c for c in candidates
            if c[1] >= max_rank_ic - RANK_IC_TOL
        ]

        best_alpha, best_score, best_mse, best_model = min(
            accepted, key=lambda c: c[2]
        )

    # 4. Save the fitted model and feature order. 
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {        
        "model": best_model,
        "features": features,
        "alpha": best_alpha,
        }, 
        OUTPUT,
    )

    print(f"Maximum validation RankIC: {max_rank_ic:.4f}")
    print(f"Selected validation CS_MSE: {best_mse:.8f}")

    elapsed = perf_counter() - start 
    print(f"Total runtime: {elapsed:.2f}s")


if __name__ == "__main__":

    main()






