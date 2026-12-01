"""Small Newton-Raphson logistic MLE for binary or fractional responses.

The designs here have at most a few dozen columns, so a direct Newton solve
is much faster than sklearn/statsmodels per call, which matters once each
estimator is refitted ~1,000 times per bootstrap. Results match an
unpenalized logistic GLM; a 1e-8 ridge keeps separated cells finite.
"""

import numpy as np
from scipy.special import expit


def logistic_mle(X, y, max_iter=100, tol=1e-10, ridge=1e-8):
    """Return (beta, inverse Hessian) for logit E[y|X] = X beta."""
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
