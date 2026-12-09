"""(iii) Iterative conditional expectation estimators (Web Appendix G).

ICE-Joint / ICE-A: Algorithms 3-4. ICE-B: Algorithm 5.
All share the outcome and backward regression objects from the spec.
"""

import numpy as np

from .common import backward_X, fit_regression, masks, outcome_X


def _initial_outcome(data, models, R, predict_rows, a):
    """Fit eta_1 on complete cases R and predict it at A = a.

    Keyword arguments:
    data -- dgp.ObservedData.
    models -- working models (uses 'outcome').
    R -- (n,) bool, complete cases, the rows the outcome is fitted on.
    predict_rows -- (n,) bool, the rows to predict on (those with all of
        L_M observed).
    a -- exposure level.

    Returns:
    (n,) array: E(Y | A = a, L) on predict_rows, NaN elsewhere.
    """
    eta_1 = fit_regression(models['outcome'],
                           outcome_X(data.A[R], data.L_O[R], data.L_M[R]), data.Y[R])
    T = np.full(data.n, np.nan)
    rows = predict_rows
    T[rows] = eta_1.predict(outcome_X(np.full(rows.sum(), a),
                                      data.L_O[rows], data.L_M[rows]))
    return T


def ice(data, models, a=1, rng=None):
    """ICE estimate: ICE-A for 'joint' and 'A' identification, ICE-B for 'B'.

    Keyword arguments: as methods.run_method; rng is unused.

    Returns:
    {'estimate': float}. Raises ValueError for an unknown identification.
    """
    ident = data.meta['identification']
    R_A, C_L, R = masks(data)
    L_O, L_M = data.L_O, data.L_M

    if ident in ('joint', 'A'):
        R_L = C_L[:, -1]
        T1 = _initial_outcome(data, models, R, R_L, a)
        eta_0 = fit_regression(models['backward'],
                               backward_X(L_O[R_L], L_M[R_L, :0]), T1[R_L])
        T0 = eta_0.predict(backward_X(L_O, L_M[:, :0]))
        return {'estimate': float(T0.mean())}

    if ident == 'B':
        q = L_M.shape[1]
        T = _initial_outcome(data, models, R, C_L[:, q], a)
        for k in range(q, 0, -1):
            fit_rows, predict_rows = C_L[:, k], C_L[:, k - 1]
            eta = fit_regression(models['backward'],
                                 backward_X(L_O[fit_rows], L_M[fit_rows, :k - 1]),
                                 T[fit_rows])
            T_next = np.full(data.n, np.nan)
            T_next[predict_rows] = eta.predict(
                backward_X(L_O[predict_rows], L_M[predict_rows, :k - 1]))
            T = T_next
        return {'estimate': float(T.mean())}

    raise ValueError(f'Unknown identification {ident!r}.')
