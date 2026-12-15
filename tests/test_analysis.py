import numpy as np
import pandas as pd

from eif.analysis import attach_forward_return, slice_date_split


def test_attach_forward_return_and_embargo():
    # 5 exchange dates; Stock A trades all 5 days, Stock B is suspended on day 3 (20221228)
    df = pd.DataFrame({
        "date": [
            20221226, 20221227, 20221228, 20221229, 20221230,
            20221226, 20221227,           20221229, 20221230,
        ],
        "wind_code": ["A"] * 5 + ["B"] * 4,
        "F04": [0.01, 0.02, 0.03, 0.04, 0.05, 0.01, 0.02, 0.04, 0.05],
    })

    out = attach_forward_return(df.copy(), horizon=3)

    a = out[out["wind_code"] == "A"].set_index("date")
    b = out[out["wind_code"] == "B"].set_index("date")

    # Stock A: 20221226 -> sum(27,28,29) = 0.09; 20221227 -> sum(28,29,30) = 0.12
    assert np.isclose(a.loc[20221226, "y_fwd_3d"], 0.09)
    assert np.isclose(a.loc[20221227, "y_fwd_3d"], 0.12)
    assert a.loc[20221226, "target_date"] == 20221229
    assert a.loc[20221228, "target_date"] == -1
    assert np.isnan(a.loc[20221228, "y_fwd_3d"])

    # Stock B: missing 20221228 breaks both 3-day windows -> must be NaN (never bridged)
    assert np.isnan(b.loc[20221226, "y_fwd_3d"])
    assert np.isnan(b.loc[20221227, "y_fwd_3d"])

    # Split embargo: ending on 20221229 must keep 20221226 (target_date=29) and drop 20221227 (target_date=30)
    sliced = slice_date_split(out, start_date=20221226, end_date=20221229)
    assert sliced["date"].unique().tolist() == [20221226]