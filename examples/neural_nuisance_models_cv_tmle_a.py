"""Compare logistic and neural outcome regressions in CV-TMLE-A.

Run from the repository root:
    python examples/neural_nuisance_models_cv_tmle_a.py
"""

from _neural_example import make_estimator_choices, print_estimates

import numpy as np
from scipy.special import expit

from missing_tmle import CVTMLEA


def generate_data(n=2000, seed=42):
    """Simulate a binary outcome and introduce missing exposure and confounder values."""
    rng = np.random.default_rng(seed)
    observed_confounders = rng.normal(size=(n, 2))
    missing_confounders = rng.normal(size=(n, 1))
    exposure = rng.integers(0, 3, n).astype(float)
    outcome = rng.binomial(
        1,
        expit(
            -.7
            + .4 * exposure
            + .5 * missing_confounders[:, 0]
            + .3 * observed_confounders[:, 0]
        ),
    )
    confounder_observed = rng.random(n) < expit(1.2 + .4 * observed_confounders[:, 0])
    exposure_observed = rng.random(n) < expit(1 + .2 * missing_confounders[:, 0])
    exposure[~exposure_observed] = np.nan
    missing_confounders[~confounder_observed] = np.nan
    return outcome, exposure, observed_confounders, missing_confounders


def main():
    outcome, exposure, observed_confounders, missing_confounders = generate_data()
    target_exposures = [2, 0, 1]
    for label, estimators in make_estimator_choices():
        # missing_tmle package call. Estimate E(Y^a) for each target exposure.
        estimates = CVTMLEA(
            outcome, exposure, observed_confounders, missing_confounders,
            target_exposures=target_exposures, estimators=estimators,
            folds=5, random_state=42,
        )
        print_estimates(label, target_exposures, estimates)


if __name__ == '__main__':
    main()
