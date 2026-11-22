"""Simple name-to-estimator lookup for probability models."""

from sklearn.linear_model import LogisticRegression
from sklearn.base import clone
from copy import deepcopy
import numpy as np


class AlwaysObserved:
    """Observation probability is exactly one; no regression is needed."""
    classes_ = np.array([0, 1])

    def predict_proba(self, X):
        return np.column_stack((np.zeros(len(X)), np.ones(len(X))))

DEFAULT_PI_ESTIMATORS = {
    'pi_A': 'multinomial_logistic',
    'pi_RA': 'logistic',
    'pi_RL': 'logistic',
}

# lbfgs uses multinomial logistic regression for more than two classes,
# and binary logistic regression otherwise. No regularization is applied.
# Add further names here as factories returning fresh model instances.
ESTIMATORS = {
    'multinomial_logistic': lambda: LogisticRegression(
        penalty=None, solver='lbfgs', max_iter=2000
    ),
    'logistic': lambda: LogisticRegression(
        penalty=None, solver='lbfgs', max_iter=2000
    ),
}


def copy_estimator(model):
    """Clone sklearn models unfitted; copy other model objects independently."""
    return clone(model) if hasattr(model, 'get_params') else deepcopy(model)


def make_estimator(choice):
    """Accept a registered name or a model with fit and predict_proba.

    Fitted probability models must expose classes_. User objects are copied,
    so passing the same model for multiple nuisance functions is safe.
    """
    if isinstance(choice, str):
        if choice not in ESTIMATORS:
            raise ValueError(f'Unknown estimator {choice!r}. Choices: {list(ESTIMATORS)}')
        model = ESTIMATORS[choice]()
    else:
        model = copy_estimator(choice)
    if not callable(getattr(model, 'fit', None)) or not callable(getattr(model, 'predict_proba', None)):
        raise TypeError('Probability estimators must provide fit and predict_proba.')
    return model
