"""Examples: neural pi estimates with logistic OR neural outcome regressions.

Run from the repository root:
    python examples/neural_nuisance_models.py
Requires NumPy, SciPy, scikit-learn, and statsmodels (no torch).
This is an in-sample point-estimation example, not an inference study.
"""

import sys
import os
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(variable, '1')

import numpy as np
from scipy.special import expit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'missing_tmle' / 'src'))
from missing_tmle import LOGISTIC_LINK_FUNCTION_SUITE, TMLEA
from neural_regression import FractionalResponseNeuralNet


def main():
    rng = np.random.default_rng(42)
    n = 2000
    observed_confounders = rng.normal(size=(n, 2))
    missing_confounders = rng.normal(size=(n, 1))
    exposure = rng.integers(0, 3, n).astype(float)
    outcome = rng.binomial(
        1,
        expit(
            -0.7
            + 0.4 * exposure
            + 0.5 * missing_confounders[:, 0]
            + 0.3 * observed_confounders[:, 0]
        ),
    )
    all_confounders_observed = rng.random(n) < expit(1.2 + .4 * observed_confounders[:, 0])
    exposure_observed = rng.random(n) < expit(1. + .2 * missing_confounders[:, 0])
    exposure[~exposure_observed] = np.nan
    missing_confounders[~all_confounders_observed] = np.nan

    probability_network = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(16,), alpha=.1, max_iter=500,
                      early_stopping=True, random_state=42),
    )
    # A model object can replace any named estimator. These three fits use
    # independent clones even though we supply the same network template.
    estimators = {
        'exposure': probability_network,   # Multiclass exposure probabilities.
        'exposure_observed': probability_network,  # Binary exposure-observation probability.
        'confounder_observed': probability_network,  # Binary confounder-observation probability.
    }
    # First run: ordinary logistic GLMs for the outcome and backward models.
    # Second run: one shared neural regression choice for both stages.
    logistic_suite = LOGISTIC_LINK_FUNCTION_SUITE.copy()
    neural_suite = LOGISTIC_LINK_FUNCTION_SUITE.copy()
    neural_suite['regression'] = FractionalResponseNeuralNet()
    target_exposures = np.array([2, 0, 1])
    for label, suite in [('Neural pi / logistic outcomes', logistic_suite),
                         ('Neural pi / neural outcomes', neural_suite)]:
        estimates = TMLEA(outcome, exposure, observed_confounders, missing_confounders,
                          target_exposures, estimators=estimators,
                          link_function_suite=suite)
        print(label)
        for target, estimate in zip(target_exposures, estimates):
            print(f'  a={target}: estimated E(Y^a)={estimate:.6f}')


if __name__ == '__main__':
    main()
