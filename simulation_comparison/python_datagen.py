"""Python simulation inputs for benchmarks that do not reproduce the R study."""

import numpy as np
from scipy.special import expit, logit, softmax


def generate_tmle_data(n=2500, n_l_o=2, n_l_m=2, n_a_levels=2, seed=42,
                       confounders_observed=.7, exposure_observed=.85):
    """Return keyword inputs accepted by both TMLEA and TMLEB.

    L_O and full L_M are independent standard normal covariates. Exposure
    has n_a_levels categories drawn from a softmax model; Y is binary.
    Observation depends on L_O, not Y or missing covariate values, so the
    generator is suitable for both estimators' missingness assumptions.
    Confounder observation is calibrated to approximately preserve the
    complete-confounder fraction as the number of L_M columns changes.
    Every exposure level is targeted, in increasing order. np.nan encodes
    missing values. This generator is independent of the original R cache.
    """
    for name, value in [('n', n), ('n_l_o', n_l_o), ('n_l_m', n_l_m), ('n_a_levels', n_a_levels)]:
        if not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f'{name} must be a positive integer.')
    if n_a_levels < 2:
        raise ValueError('Use at least two exposure levels.')
    if not 0 < confounders_observed <= 1 or not 0 < exposure_observed <= 1:
        raise ValueError('Observation probabilities must lie in (0, 1].')
    rng = np.random.default_rng(seed)
    L_O = rng.normal(size=(n, n_l_o))
    full_L_M = rng.normal(size=(n, n_l_m))
    signal = .35 * L_O[:, 0] - .25 * full_L_M[:, 0]
    scores = signal[:, None] * np.linspace(-1, 1, n_a_levels)[None, :]
    probabilities = softmax(scores, axis=1)
    full_A = (rng.random(n)[:, None] > probabilities.cumsum(axis=1)).sum(axis=1)
    outcome_mean = expit(-.4 + .6 * full_A / (n_a_levels - 1)
                         + .25 * L_O[:, 0] - .3 * full_L_M[:, 0])
    Y = rng.binomial(1, outcome_mean)
    if confounders_observed == 1:
        observed_l = np.ones((n, n_l_m), dtype=bool)
    else:
        probability_l = expit(logit(confounders_observed ** (1 / n_l_m)) + .15 * L_O[:, 0])
        observed_l = rng.random((n, n_l_m)) < probability_l[:, None]
    probability_a = (np.ones(n) if exposure_observed == 1 else
                     expit(logit(exposure_observed) + .15 * L_O[:, 0]))
    observed_a = rng.random(n) < probability_a
    L_M = np.where(observed_l, full_L_M, np.nan)
    A = np.where(observed_a, full_A, np.nan)
    return {'Y': Y, 'A': A, 'L_O': L_O, 'L_M': L_M,
            'a': np.arange(n_a_levels, dtype=float)}
