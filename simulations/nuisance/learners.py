"""Machine-learning learners for the pi (exposure/missingness) models.

Only exposure_probability, exposure_observed_probability and confounder_observed_probability change;
the outcome and backward regressions stay as the spec defines them, so e.g.
specs_name='misspecified_outcome' with an ML learner tests whether flexible probability models
rescue TMLE. Only TMLE gets the learner; CC, MI, ICE and IPW always use the spec's own models.

Learners:
    spec           the spec's own probability models (no change)
    logistic_main  main-effects logistic regression (no interactions)
    spline         spline logistic regression (additive cubic splines on
                   continuous columns, binary columns as they are, L2 penalty)
    spline_int2    spline plus all two-way interactions (products of the
                   covariates' bases)
    spline_int3    spline_int2 plus all three-way interactions

    any model     any classifier object with fit and predict_proba (for
                  example a scikit-learn pipeline). Give it as the model
                  itself, or as (name, model) to choose the name used in
                  results. It is copied (sklearn.base.clone) for every fit.

The spline learners start from DEFAULT_PARAMS (config.LEARNER_DEFAULTS); their arguments can be overridden from
Python with learner_params, a dict keyed by learner name, e.g.
{'spline': {'n_knots': 8}} (make_learner(...,
params=...), choose_models(..., learner_params=...), or a study's
'learner_params' in config.py).

ML probabilities are bounded to [0.001, 0.999] through the package's
probability_bound option: apply_learner stores config.PROBABILITY_BOUND under
models['probability_bound'] and methods/tmle.py passes it on. A probability
of exactly 0 would otherwise stop the run.

"""

import copy
from itertools import combinations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from config import LEARNER_DEFAULTS as DEFAULT_PARAMS, PROBABILITY_BOUND  # noqa: F401
from .working_models import DesignLogisticClassifier

PROBABILITY_MODEL_KEYS = ('exposure', 'exposure_observed', 'confounder_observed')
LEARNERS = ('spec', 'logistic_main', 'spline', 'spline_int2', 'spline_int3')



class SplineLogistic(ClassifierMixin, BaseEstimator):
    """L2-penalized logistic regression on cubic-spline bases of the
    continuous columns (more than two distinct values) and the other columns
    as they are. With interactions = 2 or 3, products of the columns' bases
    for every pair (and triple) of covariates are added (tensor products).

    Each continuous column is standardized before its spline basis is built
    (SplineTransformer's default knots: evenly spaced over the training rows' range). exposure
    column with two or fewer distinct values in the training rows is used as it is.

    Keyword arguments:
    n_knots -- knots per spline basis (default 5).
    degree -- spline degree (default 3, cubic).
    C -- inverse L2 penalty strength, as in LogisticRegression (default 1.0).
    interactions -- 1 (additive), 2 (adds two-way products) or 3 (adds
        two- and three-way products) (default 1).
    """

    def __init__(self, n_knots=5, degree=3, C=1.0, interactions=1):
        self.n_knots, self.degree, self.C, self.interactions = n_knots, degree, C, interactions

    def _blocks(self, X):
        """One block per column: its spline basis (continuous) or the column itself."""
        return [self.splines_[j].transform(X[:, [j]]) if j in self.splines_ else X[:, [j]]
                for j in range(X.shape[1])]

    def _design(self, X):
        """The blocks side by side, plus their products up to self.interactions-way."""
        blocks = self._blocks(np.asarray(X, dtype=float))
        columns = list(blocks)
        for d in range(2, self.interactions + 1):
            for S in combinations(range(len(blocks)), d):
                product = blocks[S[0]]
                for j in S[1:]:
                    product = (product[:, :, None] * blocks[j][:, None, :]).reshape(
                        len(product), -1
                    )
                columns.append(product)
        return np.column_stack(columns)

    def fit(self, X, y):
        """Fit on (m, d) X and (m,) binary y; returns self."""
        X = np.asarray(X, dtype=float)
        self.splines_ = {j: make_pipeline(StandardScaler(), SplineTransformer(
            n_knots=self.n_knots, degree=self.degree)).fit(X[:, [j]])
            for j in range(X.shape[1]) if len(np.unique(X[:, j])) > 2}
        self.model_ = LogisticRegression(C=self.C, max_iter=1000).fit(self._design(X), y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        """(m, 2) probabilities, columns in classes_ order."""
        return self.model_.predict_proba(self._design(X))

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
    """The name of a learner, as used in raw.csv and the run's settings.

    Keyword arguments:
    learner -- a built-in name (returned as it is, even if unknown), a
        (name, model) pair, or a model object.

    Returns:
    str: the name, the pair's name, or the model's class name. A pair whose
    name is a built-in learner name raises ValueError.
    """
    if isinstance(learner, str):
        return learner
    if isinstance(learner, tuple) and len(learner) == 2 and isinstance(learner[0], str):
        if learner[0] in LEARNERS:
            raise ValueError(f'{learner[0]!r} is a built-in learner name; give the model another name.')
        return learner[0]
    return type(learner).__name__


def learner_settings(learner, params=None):
    """The full settings a learner is built with, saved in settings.json.

    Keyword arguments:
    learner -- a built-in name, a model object or a (name, model) pair.
    params -- overrides of the built-in learner's DEFAULT_PARAMS (default
        None). Passing params for a model object, or for a built-in learner
        without settings ('spec', 'logistic_main'), raises ValueError.

    Returns:
    dict of settings for a spline learner, the model's repr (str) for a
    model object, or None for 'spec' and 'logistic_main'.
    """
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
    """A fresh, unfitted pi-model learner.

    Keyword arguments:
    learner -- a built-in name other than 'spec', a model object with fit and
        predict_proba, or a (name, model) pair. Model objects are copied
        (sklearn clone, else a deep copy) and every random_state left as
        None, nested ones included, is set to seed.
    seed -- random_state given to model objects (default 0).
    params -- overrides of a built-in learner's DEFAULT_PARAMS (default None).

    Returns:
    the model. Raises ValueError for 'spec' or an unknown name, and for
    params with a model object; TypeError for an object without fit and
    predict_proba.
    """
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
        return model
    name = learner_name(learner)
    if name not in LEARNERS or name == 'spec':
        raise ValueError(f'Unknown learner {name!r}; choose from {LEARNERS[1:]}.')
    settings = learner_settings(name, params)
    if name == 'logistic_main':
        return DesignLogisticClassifier(None)
    return SplineLogistic(**settings)


def uses_pi(method_name):
    """True for TMLE and CVTMLE (with or without a variant suffix): the methods that take a learner."""
    return method_name.split('-')[0] in ('TMLE', 'CVTMLE')


def apply_learner(models, learner, seed=0, params=None):
    """Return a copy of models with the probability models swapped for a learner.

    With learner 'spec' the models are returned unchanged. Every learner but
    'spec' and 'logistic_main' also sets models['probability_bound'] to
    PROBABILITY_BOUND. Use choose_models(..., learner=...) rather than
    calling this directly.

    Keyword arguments:
    models -- dict from build_paper_models or build_family_models.
    learner -- as for make_learner, or 'spec'.
    seed -- random_state for model objects (default 0).
    params -- overrides of a built-in learner's DEFAULT_PARAMS (default None).

    Returns:
    a new dict; exposure_probability, exposure_observed_probability and
    confounder_observed_probability each get their own fresh learner.
    """
    models = dict(models)
    name = learner_name(learner)
    if name != 'spec':
        for key in PROBABILITY_MODEL_KEYS:
            models[key] = make_learner(learner, seed, params)
        if name != 'logistic_main':
            models['probability_bound'] = PROBABILITY_BOUND
    return models
