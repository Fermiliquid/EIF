"""Daily-balanced Ridge regression."""

import numpy as np 
from sklearn.linear_model import Ridge



def fit_ridge(X, y, dates, alpha):
    """Fit one pooled Ridge model, giving each date equal weight. 
    Input data: X -> (T * U_t) * features, y -> T * U_t, weights -> T * U_t"""

    # day_idx contains the info of [0, 0, 1, 1, 1, ...] the list of day index of unique day
    # _[day_idx] recover the original dates
    # counts[day_idx] -> T * U_t, while same day has same weight across different stocks
    _, day_idx, counts = np.unique(
        dates, return_inverse=True, return_counts=True 
    )

    # counts = the number of stocks at each day, list -> T
    # len(counts) = T, total timeline
    # the weights needs to be expanded to U_t
    weights = 1.0 / (len(counts) * counts[day_idx])

    model = Ridge(alpha=alpha)      # initialization
    model.fit(X, y, sample_weight=weights)

    return model 

