"""Machine-learning learners for the pi (exposure/missingness) models.

Only pi_A, pi_RA and pi_RL change; the outcome and backward regressions stay
as the spec defines them, so e.g. specs_name='misspecified_outcome' with an ML
learner tests whether flexible pi models rescue TMLE. Only TMLE gets the
learner; CC, MI, ICE and IPW always use the spec's own models.

Learners:
    spec           the spec's own pi models (no change; formerly 'parametric')
    logistic_main  main-effects logistic regression (no interactions)
    rf             random forest
    gbm            histogram gradient boosting
    mlp            neural network

    any model     any classifier object with fit and predict_proba (for
                  example a scikit-learn pipeline). Give it as the model
                  itself, or as (name, model) to choose the name used in
                  results. It is copied (sklearn.base.clone) for every fit.

rf, gbm and mlp start from DEFAULT_PARAMS; any of their scikit-learn
arguments can be overridden from Python with learner_params, a dict keyed by
learner name, e.g. {'mlp': {'hidden_layer_sizes': [64]}} (make_learner(...,
params=...), choose_models(..., learner_params=...), or a study's
'learner_params' in config.py).

ML probabilities are bounded to [0.001, 0.999]: the package does not clip,
and a tree that predicts exactly 0 would otherwise stop the run.

"""

import copy

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .working_models import DesignLogisticClassifier

PI_KEYS = ('pi_A', 'pi_RA', 'pi_RL')
LEARNERS = ('spec', 'logistic_main', 'rf', 'gbm', 'mlp')
OLD_NAMES = {'parametric': 'spec'}      # learner names in earlier results
PROBABILITY_BOUND = 1e-3

# The fixed MLP used in the family studies. Any MLPClassifier argument can be overridden.
# (Step 3's results used hidden_layer_sizes=(16,), alpha=0.1.)
MLP_PARAMS = {'hidden_layer_sizes': (32, 16), 'alpha': 1e-3, 'max_iter': 500,
              'early_stopping': True}
DEFAULT_PARAMS = {
    'rf': {'n_estimators': 200, 'min_samples_leaf': 20},
    'gbm': {'max_iter': 100, 'learning_rate': .1},
    'mlp': MLP_PARAMS,
}


def _model_of(learner):
    """The model object of a learner given as a model or (name, model); else None."""
    if isinstance(learner, tuple) and len(learner) == 2 and isinstance(learner[0], str):
        return learner[1]
    return None if isinstance(learner, str) else learner


def _fresh(model):
    """An unfitted copy: scikit-learn's clone, or a deep copy for other models."""
    try:
        return clone(model)
    except TypeError:          # not a scikit-learn estimator
        return copy.deepcopy(model)


def learner_name(learner):
    """The name of a learner: a built-in name (accepting names from earlier
    results), the name given with a (name, model) pair, or the model's class."""
    if isinstance(learner, str):
        return OLD_NAMES.get(learner, learner)
    if isinstance(learner, tuple) and len(learner) == 2 and isinstance(learner[0], str):
        if learner[0] in LEARNERS or learner[0] in OLD_NAMES:
            raise ValueError(f'{learner[0]!r} is a built-in learner name; give the model another name.')
        return learner[0]
    return type(learner).__name__


def learner_settings(learner, params=None):
    """The full settings a learner is built with: its defaults plus params,
    or for a model object its repr. Saved with each run."""
    model = _model_of(learner)
    if model is not None:
        if params:
            raise ValueError('Set a model object\'s settings on the object itself.')
        return repr(model)
    name = learner_name(learner)
    if name not in DEFAULT_PARAMS:
        if params:
            raise ValueError(f'Learner {name!r} has no settings to override.')
        return None
    return dict(DEFAULT_PARAMS[name], **(params or {}))


def make_learner(learner, seed=0, params=None):
    """A fresh pi-model learner: a built-in name (params override its
    DEFAULT_PARAMS), a model object, or (name, model). Model objects are
    cloned, given random_state=seed if they have one left unset, and their
    probabilities are bounded like the built-in ML learners'."""
    model = _model_of(learner)
    if model is not None:
        if params:
            raise ValueError('Set a model object\'s settings on the object itself.')
        if not (callable(getattr(model, 'fit', None)) and callable(getattr(model, 'predict_proba', None))):
            raise TypeError(f'A learner model needs fit and predict_proba; got {type(model).__name__}.')
        model = _fresh(model)
        if callable(getattr(model, 'get_params', None)):    # seed every unset random_state, nested ones too
            unset = {key: seed for key, value in model.get_params().items()
                     if key.split('__')[-1] == 'random_state' and value is None}
            if unset:
                model.set_params(**unset)
        return BoundedClassifier(model)
    name = learner_name(learner)
    if name not in LEARNERS or name == 'spec':
        raise ValueError(f'Unknown learner {name!r}; choose from {LEARNERS[1:]}.')
    settings = learner_settings(name, params)
    if name == 'logistic_main':
        return DesignLogisticClassifier(None)
    settings.setdefault('random_state', seed)
    if name == 'rf':
        return BoundedClassifier(RandomForestClassifier(**settings))
    if name == 'gbm':
        return BoundedClassifier(HistGradientBoostingClassifier(**settings))
    if 'hidden_layer_sizes' in settings:
        sizes = settings['hidden_layer_sizes']
        settings['hidden_layer_sizes'] = (sizes,) if np.isscalar(sizes) else tuple(sizes)
    return BoundedClassifier(make_pipeline(StandardScaler(), MLPClassifier(**settings)))


def uses_pi(method_name):
    return method_name.split('-')[0] == 'TMLE'


class BoundedClassifier:
    """Bound predicted probabilities to [b, 1 - b] (binary classifiers)."""

    def __init__(self, base, bound=PROBABILITY_BOUND):
        self.base, self.bound = base, bound

    def fit(self, X, y):
        self.model_ = _fresh(self.base).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        p = np.clip(self.model_.predict_proba(X)[:, 1], self.bound, 1 - self.bound)
        return np.column_stack((1 - p, p))


def apply_learner(models, learner, seed=0, params=None):
    """Return a copy of models with the pi models swapped for a learner.
    With learner 'spec' the models are returned unchanged. Use
    choose_models(..., learner=...) rather than calling this directly."""
    models = dict(models)
    if learner_name(learner) != 'spec':
        for key in PI_KEYS:
            models[key] = make_learner(learner, seed, params)
    return models
