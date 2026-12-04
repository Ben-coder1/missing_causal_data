"""Step 3: machine-learning learners for the pi (exposure/missingness) models.

Only pi_A, pi_RA and pi_RL change; the outcome and backward regressions stay
as the spec defines them, so e.g. spec='misspecified_outcome' with an ML
learner tests whether flexible pi models rescue TMLE. Only TMLE gets the
learner; CC, MI, ICE and IPW stay parametric.

Learners:
    parametric     the spec's own logistic models (no change)
    logistic_main  main-effects logistic regression (no interactions)
    rf             random forest
    gbm            histogram gradient boosting
    mlp            neural network; settings in MLP_PARAMS, overridable per run
                   (make_learner(..., mlp_params=...), run_study.py --mlp-params)

ML probabilities are bounded to [0.001, 0.999]: the package does not clip,
and a tree that predicts exactly 0 would otherwise stop the run.

"""

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .specs import DesignLogisticClassifier

PI_KEYS = ('pi_A', 'pi_RA', 'pi_RL')
LEARNERS = ('parametric', 'logistic_main', 'rf', 'gbm', 'mlp')
PROBABILITY_BOUND = 1e-3

# The fixed MLP used in step 4. Any MLPClassifier argument can be overridden.
# (Step 3's results used hidden_layer_sizes=(16,), alpha=0.1.)
MLP_PARAMS = {'hidden_layer_sizes': (32, 16), 'alpha': 1e-3, 'max_iter': 500,
              'early_stopping': True}


def make_learner(name, seed=0, mlp_params=None):
    if name == 'logistic_main':
        return DesignLogisticClassifier(None)
    if name == 'rf':
        return BoundedClassifier(RandomForestClassifier(
            n_estimators=200, min_samples_leaf=20, random_state=seed))
    if name == 'gbm':
        return BoundedClassifier(HistGradientBoostingClassifier(
            max_iter=100, learning_rate=.1, random_state=seed))
    if name == 'mlp':
        params = dict(MLP_PARAMS, **(mlp_params or {}))
        if 'hidden_layer_sizes' in params:
            sizes = params['hidden_layer_sizes']
            params['hidden_layer_sizes'] = (sizes,) if np.isscalar(sizes) else tuple(sizes)
        params.setdefault('random_state', seed)
        return BoundedClassifier(make_pipeline(StandardScaler(), MLPClassifier(**params)))
    raise ValueError(f'Unknown learner {name!r}; choose from {LEARNERS}.')


def uses_pi(method_name):
    return method_name.split('-')[0] == 'TMLE'


class BoundedClassifier:
    """Bound predicted probabilities to [b, 1 - b] (binary classifiers)."""

    def __init__(self, base, bound=PROBABILITY_BOUND):
        self.base, self.bound = base, bound

    def fit(self, X, y):
        self.model_ = clone(self.base).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        p = np.clip(self.model_.predict_proba(X)[:, 1], self.bound, 1 - self.bound)
        return np.column_stack((1 - p, p))


def apply_learner(models, data, learner, seed=0, mlp_params=None):
    """Return (models, data) with the pi models swapped for an ML learner."""
    models = dict(models)
    if learner != 'parametric':
        for key in PI_KEYS:
            models[key] = make_learner(learner, seed, mlp_params)
    return models, data
