"""Simple name-to-estimator lookup for probability models."""

from sklearn.linear_model import LogisticRegression
from sklearn.base import clone
from copy import deepcopy
import numpy as np


class AlwaysObserved:
    """Stand-in observation model whose probability of being observed is exactly one.

    Used for the exposure_observed model or a confounder_observed stage model when every eligible
    row is observed, so no regression is fitted. Its classes_ are [0, 1], so class True (== 1) is
    found by predict_class_probability.

    Keyword arguments:
    None; the constructor takes no arguments.

    Returns:
    model -- an AlwaysObserved instance, usable as a fitted model.
    """
    classes_ = np.array([0, 1])

    def predict_proba(self, X):
        """Return probability 0 for class 0 and 1 for class 1 on every row.

        Keyword arguments:
        X -- predictors with one row per subject; only their number is used.

        Returns:
        probabilities -- (len(X), 2) array with columns [0, 1] following classes_.
        """
        return np.column_stack((np.zeros(len(X)), np.ones(len(X))))

DEFAULT_PROBABILITY_ESTIMATORS = {
    'exposure': 'multinomial_logistic',
    'exposure_observed': 'logistic',
    'confounder_observed': 'logistic',
}

# lbfgs uses multinomial logistic regression for more than two classes,
# and binary logistic regression otherwise. No regularization is applied:
# C=np.inf turns the penalty off (scikit-learn 1.8 deprecated penalty=None,
# and 1.10 removes it). Add further names here as factories returning fresh
# model instances.
ESTIMATORS = {
    'multinomial_logistic': lambda: LogisticRegression(
        C=np.inf, solver='lbfgs', max_iter=2000
    ),
    'logistic': lambda: LogisticRegression(
        C=np.inf, solver='lbfgs', max_iter=2000
    ),
}


def copy_estimator(model):
    """Copy a model so fits do not change the caller's object.

    Keyword arguments:
    model -- a model object. scikit-learn estimators (those with get_params)
        are passed to sklearn.base.clone, which normally returns an unfitted
        copy; other objects are deep-copied, keeping any fitted state.

    Returns:
    copy -- the clone or deep copy of model.
    """
    return clone(model) if hasattr(model, 'get_params') else deepcopy(model)
