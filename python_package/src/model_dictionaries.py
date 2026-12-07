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
    """Clone sklearn models unfitted; copy other model objects independently."""
    return clone(model) if hasattr(model, 'get_params') else deepcopy(model)
