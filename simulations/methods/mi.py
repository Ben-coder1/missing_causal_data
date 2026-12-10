"""(ii) Multiple imputation by chained equations, then complete-data TMLE.

Follows the paper's main text (mice, then complete-data TMLE), with m = 50 imputations as
in the authors' R code (impnum = 50; config.MI_IMPUTATIONS). Their MI code differs from this: it adds
an observed_confounders x outcome imputation term and replaces the TMLE by an inverse-probability-
weighted outcome fit among the treated. Uses mice's
defaults for binary variables otherwise: maxit = 5
iterations, method 'logreg' (proper imputation: draw coefficients from
their approximate posterior, then draw values), with every other variable
(outcome, observed_confounders, exposure, missing_confounders) as a main-effect predictor, and
starting values drawn at random from the observed values. The MI estimate averages the m
complete-data TMLE estimates (Web Appendix F).

Not a copy of the authors' MI scripts: see "Differences from the authors'
MI code" in simulations/README.md.
"""

import numpy as np
from scipy.special import expit

from config import MI_IMPUTATIONS, MI_ITERATIONS
from nuisance.fast_logistic import logistic_mle
from .common import MethodNotAvailable
from .tmle import complete_data_tmle


def impute_once(variables, missing, rng):
    """One chained-equations run (config.MI_ITERATIONS sweeps) for binary variables.

    Keyword arguments:
    variables -- (n, v) array, NaN where missing; every column with missing
        values must be binary 0/1.
    missing -- (n, v) bool mask, True where variables is NaN.
    rng -- numpy Generator.

    Returns:
    (n, v) copy with every missing cell filled with 0. or 1.; observed cells
    unchanged.
    """
    data = variables.copy()
    for j in range(data.shape[1]):
        miss = missing[:, j]
        if miss.any():
            data[miss, j] = rng.choice(data[~miss, j], size=miss.sum())
    for _ in range(MI_ITERATIONS):
        for j in range(data.shape[1]):
            miss = missing[:, j]
            if not miss.any():
                continue
            X = np.column_stack((np.ones(len(data)), np.delete(data, j, axis=1)))
            beta, cov = logistic_mle(X[~miss], data[~miss, j])
            beta_star = rng.multivariate_normal(beta, cov)
            data[miss, j] = (rng.random(miss.sum()) < expit(X[miss] @ beta_star))
    return data


def multiple_imputation(data, models, target_exposure=1, rng=None):
    """MI estimate: average of complete-data TMLE over config.MI_IMPUTATIONS imputed datasets.

    Keyword arguments: as methods.run_method; rng draws the imputations
    (None: fresh entropy, so not reproducible).

    Returns:
    {'estimate': float}. Raises MethodNotAvailable when a variable with
    missing values is not binary (e.g. a continuous missing_confounders in D1-D4).
    """
    rng = np.random.default_rng() if rng is None else rng
    n_observed_confounders, n_missing_confounders = (
        data.observed_confounders.shape[1],
        data.missing_confounders.shape[1],
    )
    # Column order: outcome, observed_confounders..., exposure, missing_confounders...
    variables = np.column_stack((data.outcome, data.observed_confounders, data.exposure,
                                 data.missing_confounders))
    missing = np.isnan(variables)
    for j in np.flatnonzero(missing.any(axis=0)):
        if not np.isin(variables[~missing[:, j], j], (0., 1.)).all():
            raise MethodNotAvailable('MI imputes binary variables only; a variable with '
                                     'missing values is not binary.')
    estimates = []
    for _ in range(MI_IMPUTATIONS):
        filled = impute_once(variables, missing, rng)
        exposure = filled[:, 1 + n_observed_confounders]
        missing_confounders = filled[
            :, 2 + n_observed_confounders : 2 + n_observed_confounders + n_missing_confounders
        ]
        estimates.append(complete_data_tmle(data.outcome, exposure, data.observed_confounders,
                                            missing_confounders, models, target_exposure))
    return {'estimate': float(np.mean(estimates))}
