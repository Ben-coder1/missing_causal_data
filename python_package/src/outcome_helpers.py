"""Initial outcome fitting and prediction shared by TMLE-A and TMLE-B."""

import numpy as np


def fit_eta_1(Y, A, L, R, link_function_suite):
    """Fit the initial outcome model on complete cases using [1, A, L]."""
    X = np.column_stack((np.ones(R.sum()), A[R], L[R]))
    return link_function_suite['estimate_eta_1'](X, Y[R])


def predict_T_1_initial(eta_1, L, R_L, a):
    """Predict E(Y | A=a[j], L, R=1) wherever all confounders are observed.

    R_L is a one-dimensional mask; TMLE-B supplies C_L[:, -1]. The result
    has shape (n, len(a)), with NaN outside this mask. This is T_1_initial
    for TMLE-A and T_q_initial for TMLE-B.
    """
    T_1_initial = np.full((len(L), len(a)), np.nan)
    for j, a_value in enumerate(a):
        X = np.column_stack((
            np.ones(R_L.sum()),
            np.full(R_L.sum(), a_value),
            L[R_L],
        ))
        T_1_initial[R_L, j] = eta_1.predict(X)
    return T_1_initial
