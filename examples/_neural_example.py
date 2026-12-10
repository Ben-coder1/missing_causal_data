"""Neural model setup and output shared by the runnable examples."""

import os
import sys
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(variable, '1')

from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'missing_tmle' / 'src'))
from missing_tmle import FractionalClassifierRegressor


def make_estimator_choices():
    """Prepare the two sets of nuisance models used in each comparison."""
    probability_network = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(16,), alpha=.1, max_iter=500,
                      early_stopping=True, random_state=42),
    )
    # missing_tmle clones this template separately for each probability model.
    estimators = {
        'exposure': probability_network,
        'exposure_observed': probability_network,
        'confounder_observed': probability_network,
    }
    # missing_tmle adapts the classifier to the fractional backward responses.
    neural_regressor = FractionalClassifierRegressor(make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(8,), activation='tanh', solver='lbfgs',
                      alpha=.1, max_iter=500, random_state=42),
    ))
    neural_estimators = dict(estimators, outcome=neural_regressor, backward=neural_regressor)
    return [
        ('Neural pi / logistic outcomes', estimators),
        ('Neural pi / neural outcomes', neural_estimators),
    ]


def print_estimates(label, target_exposures, estimates):
    print(label)
    for target, estimate in zip(target_exposures, estimates):
        print(f'  a={target}: estimated E(Y^a)={estimate:.6f}')
