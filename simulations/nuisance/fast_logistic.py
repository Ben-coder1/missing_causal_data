"""Small Newton-Raphson logistic MLE for binary or fractional responses.

The designs here have at most a few dozen columns, so a direct Newton solve
is much faster than sklearn/statsmodels per call, which matters once each
estimator is refitted ~1,000 times per bootstrap. Results match an
unpenalized logistic GLM; a 1e-8 ridge keeps separated cells finite.
"""

import numpy as np
from scipy.special import expit


def logistic_mle(X, y, max_iter=100, tol=1e-10, ridge=1e-8):
    """Fit logit E[y | X] = X beta by Newton-Raphson.

    Keyword arguments:
    X -- (m, d) design; include a column of ones for an intercept (none is added).
    y -- (m,) response in [0, 1]: binary, boolean or fractional.
    max_iter -- Newton steps at most; no warning if it stops before
        converging (default 100).
    tol -- stop when every coefficient moves less than this (default 1e-10).
    ridge -- L2 penalty (ridge / 2) |beta|^2: a number for every
        coefficient, or a (d,) array of per-coefficient penalties (default 1e-8).

    Returns:
    (beta, cov): beta (d,) coefficients; cov (d, d) inverse of the penalized
    Hessian at beta, the approximate covariance MI draws coefficients from.
    """
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    beta = np.zeros(X.shape[1])
    penalty = ridge * np.eye(X.shape[1])
    for _ in range(max_iter):
        p = expit(X @ beta)
        H = X.T @ (X * (p * (1 - p))[:, None]) + penalty
        step = np.linalg.solve(H, X.T @ (y - p) - penalty @ beta)
        beta += step
        if np.max(np.abs(step)) < tol:
            break
    p = expit(X @ beta)
    H = X.T @ (X * (p * (1 - p))[:, None]) + penalty
    return beta, np.linalg.inv(H)
