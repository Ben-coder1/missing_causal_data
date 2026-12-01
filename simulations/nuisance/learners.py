"""Step 3: machine-learning learners for the pi (exposure/missingness) models.

Only pi_A, pi_RA and pi_RL change; the outcome and backward regressions stay
as the spec defines them, so e.g. spec='misspecified_outcome' with an ML
learner tests whether flexible pi models rescue TMLE. Only methods that use
pi models (IPW and TMLE) get the learner; CC, MI and ICE stay parametric.

Learners:
    parametric     the spec's own logistic models (no change)
    logistic_main  main-effects logistic regression (no interactions)
    rf             random forest
    gbm            histogram gradient boosting
    mlp            small neural network (as in examples/neural_nuisance_models.py)

ML probabilities are bounded to [0.001, 0.999]: the package does not clip,
and a tree that predicts exactly 0 would otherwise stop the run.

Cross-fitting (crossfit=K > 0): the package fits each pi model on whatever
rows it is given, so cross-fitting is done without modifying it. A row id is
prepended to L_O; every model wrapper strips it before fitting, and the
pi models use it to fit K fold models and predict each row from the model
that did not see that row's fold. Bootstrap duplicates share an id, so they
stay in the same fold.
"""

from copy import deepcopy
from dataclasses import replace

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


def make_learner(name, seed=0):
    if name == 'logistic_main':
        return DesignLogisticClassifier(None)
    if name == 'rf':
        return BoundedClassifier(RandomForestClassifier(
            n_estimators=200, min_samples_leaf=20, random_state=seed))
    if name == 'gbm':
        return BoundedClassifier(HistGradientBoostingClassifier(
            max_iter=100, learning_rate=.1, random_state=seed))
    if name == 'mlp':
        return BoundedClassifier(make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(16,), alpha=.1, max_iter=500,
            early_stopping=True, random_state=seed)))
    raise ValueError(f'Unknown learner {name!r}; choose from {LEARNERS}.')


def uses_pi(method_name):
    return method_name.split('-')[0] in ('IPW', 'TMLE')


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


def _copy(model):
    return clone(model) if hasattr(model, 'get_params') else deepcopy(model)


class StripColumn:
    """Drop the row-id column before fitting/predicting (regressions)."""

    def __init__(self, base, column):
        self.base, self.column = base, column

    def fit(self, X, y):
        self.model_ = _copy(self.base).fit(np.delete(np.asarray(X, float), self.column, 1), y)
        return self

    def predict(self, X):
        return self.model_.predict(np.delete(np.asarray(X, float), self.column, 1))


class CrossFitClassifier:
    """K-fold cross-fitted classifier keyed on a row-id column."""

    def __init__(self, base, folds, column=0):
        self.base, self.folds, self.column = base, folds, column

    def _split(self, X):
        X = np.asarray(X, float)
        fold = X[:, self.column].astype(np.int64) % self.folds
        return fold, np.delete(X, self.column, 1)

    def fit(self, X, y):
        fold, Z = self._split(X)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.models_ = []
        for k in range(self.folds):
            train = fold != k
            if np.unique(y[train]).size < 2:
                raise ValueError('A cross-fitting fold has a single class.')
            self.models_.append(_copy(self.base).fit(Z[train], y[train]))
        return self

    def predict_proba(self, X):
        fold, Z = self._split(X)
        out = np.empty((len(Z), len(self.classes_)))
        for k, model in enumerate(self.models_):
            rows = fold == k
            if rows.any():
                p = model.predict_proba(Z[rows])
                out[rows] = p[:, np.searchsorted(model.classes_, self.classes_)]
        return out


def apply_learner(models, data, learner, crossfit=0, seed=0):
    """Return (models, data) with ML pi models and, if crossfit, a row id."""
    models = dict(models)
    if learner != 'parametric':
        for key in PI_KEYS:
            models[key] = make_learner(learner, seed)
    if not crossfit:
        return models, data
    ids = np.arange(data.n, dtype=float)[:, None]
    data = replace(data, L_O=np.column_stack((ids, data.L_O)))
    for key in PI_KEYS:
        models[key] = CrossFitClassifier(models[key], crossfit, column=0)
    # eta_1 layout [1, A, id, ...]; backward layout [1, id, ...].
    models['outcome'] = StripColumn(models['outcome'], 2)
    models['backward'] = StripColumn(models['backward'], 1)
    return models, data
