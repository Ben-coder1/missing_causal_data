"""Initial outcome fitting and prediction shared by TMLE-A and TMLE-B."""

import numpy as np


def fit_eta_1(Y, A, L, R, link_function_suite):
    """Fit the initial outcome model eta_1 on complete cases, with predictors [1, A, L].

    Keyword arguments:
    Y -- (n,) outcome.
    A -- (n,) exposure, np.nan where missing.
    L -- (n, p+q) all confounders [L_O, L_M], np.nan where missing.
    R -- (n,) boolean complete-case mask: A observed and every confounder
        observed. Only these rows are used.
    link_function_suite -- resolved link function suite; its estimate_eta_1
        fitting function (X, y) is called.

    Returns:
    eta_1 -- fitted model whose predict(X) gives E(Y | A, L, R = 1) on the
        outcome-mean scale for X with columns [1, A, L].
    """
    X = np.column_stack((np.ones(R.sum()), A[R], L[R]))
    return link_function_suite['estimate_eta_1'](X, Y[R])


def predict_T_1_initial(eta_1, L, R_L, a):
    """Predict E(Y | A = a_j, L, R = 1) for each target wherever all confounders are observed.

    The prediction sets A to each target in turn, so it is made on every row of
    the mask, including rows whose A is missing or differs from the target.
    This is T_1_initial for TMLE-A and T_q_initial for TMLE-B.

    Keyword arguments:
    eta_1 -- fitted outcome model from fit_eta_1.
    L -- (n, p+q) all confounders [L_O, L_M], np.nan where missing.
    R_L -- (n,) boolean mask of the rows to predict on, normally the rows with
        every confounder observed (TMLE-B passes C_L[:, -1]; the cross-fitted
        versions pass a fold's rows within that mask).
    a -- (J,) target exposure values.

    Returns:
    T_1_initial -- (n, J) array; column j holds the predictions at A = a[j] on
        the R_L rows and NaN elsewhere.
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
