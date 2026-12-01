"""Helpers shared by the estimators: fitting templates and stage masks."""

from copy import deepcopy

import numpy as np
from sklearn.base import clone

from _package import AlwaysObserved


class MethodNotAvailable(Exception):
    """The method has no variant for this scenario's identifying assumption."""


def copy_model(template):
    return clone(template) if hasattr(template, 'get_params') else deepcopy(template)


def fit_classifier(template, X, y):
    """Fit a copy of `template`; P = 1 exactly if every response is 1."""
    y = np.asarray(y, dtype=bool)
    if y.all():
        return AlwaysObserved()
    return copy_model(template).fit(X, y)


def fit_regression(template, X, y):
    return copy_model(template).fit(X, y)


def prob(model, X, value):
    """P(class == value | X), selecting the column by class label."""
    column = np.flatnonzero(model.classes_ == value)
    if column.size != 1:
        raise ValueError(f'Model has no class {value!r}.')
    return model.predict_proba(X)[:, column[0]]


def masks(data):
    """R_A, cumulative confounder masks C_L (n, q+1), and complete cases R."""
    R_A = data.R_A
    C_L = np.column_stack((np.ones(data.n, bool),
                           np.logical_and.accumulate(data.R_L, axis=1)))
    return R_A, C_L, R_A & C_L[:, -1]


def outcome_X(A_values, L_O, L_M):
    """Package layout for eta_1: [1, A, L_O, L_M]."""
    return np.column_stack((np.ones(len(L_O)), A_values, L_O, L_M))


def backward_X(L_O, L_M_prefix):
    """Package layout for backward regressions: [1, L_O, L_M[:k-1]]."""
    return np.column_stack((np.ones(len(L_O)), L_O, L_M_prefix))
