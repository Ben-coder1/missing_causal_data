"""Helpers shared by the estimators: fitting templates and stage masks."""

from copy import deepcopy

import numpy as np
from sklearn.base import clone

from _package import AlwaysObserved


class MethodNotAvailable(Exception):
    """The method has no variant for this scenario's identifying assumption."""


def copy_model(template):
    """An unfitted copy of a model template: sklearn clone, or a deep copy for other objects."""
    return clone(template) if hasattr(template, 'get_params') else deepcopy(template)


def fit_classifier(template, X, y):
    """Fit a copy of `template` to a binary response.

    Keyword arguments:
    template -- unfitted classifier with fit and predict_proba.
    X -- (m, d) design for the rows to fit.
    y -- (m,) response, converted to bool (so 0/1 or masks both work).

    Returns:
    the fitted copy; or, when every response is True/1 (e.g. nothing
    missing at a stage), the package's AlwaysObserved, which predicts
    P(1) = 1 exactly and has classes_ [0, 1]. For exposure_probability that means every
    fitted row is exposed, and P(exposure = 1) is set to 1.
    """
    y = np.asarray(y, dtype=bool)
    if y.all():
        return AlwaysObserved()
    return copy_model(template).fit(X, y)


def fit_regression(template, X, y):
    """Fit a copy of a regression template (fit and predict) to X, y; returns the fitted copy."""
    return copy_model(template).fit(X, y)


def class_probability(model, X, value):
    """P(class == value | X), selecting the predict_proba column by class label.

    Keyword arguments:
    model -- fitted classifier with classes_ and predict_proba.
    X -- (m, d) design.
    value -- the class label: the exposure level a for the exposure model, True for an
        observation model (fitted on boolean responses).

    Returns:
    (m,) probabilities. Raises ValueError if value is not one of classes_.
    """
    column = np.flatnonzero(model.classes_ == value)
    if column.size != 1:
        raise ValueError(f'Model has no class {value!r}.')
    return model.predict_proba(X)[:, column[0]]


def masks(data):
    """Observation masks of a dataset.

    Keyword arguments:
    data -- dgp.ObservedData.

    Returns:
    (exposure_observed, observed_through_stage, complete_case):
    exposure_observed -- (n,) bool, exposure observed.
    observed_through_stage -- (n, q + 1) bool, cumulative: column 0 is all True, column k is
        True when missing_confounders columns 0..k-1 are all observed, so
        observed_through_stage[:, -1] means all of missing_confounders is observed.
    complete_case -- (n,) bool, complete cases: exposure_observed & observed_through_stage[:, -1].
    """
    exposure_observed = data.exposure_observed
    observed_through_stage = np.column_stack(
        (np.ones(data.n, bool), np.logical_and.accumulate(data.each_confounder_observed, axis=1))
    )
    return (
        exposure_observed,
        observed_through_stage,
        exposure_observed & observed_through_stage[:, -1],
    )


def outcome_design(exposure_values, observed_confounders, missing_confounders):
    """Package layout for the outcome model: (m, 1 + 1 + p + q) array
    [1, exposure, observed_confounders, missing_confounders].

    exposure_values is (m,): the observed exposure when fitting, a constant array of the
    exposure level a when predicting.
    """
    return np.column_stack((np.ones(len(observed_confounders)), exposure_values,
                            observed_confounders, missing_confounders))


def backward_design(observed_confounders, earlier_missing_confounders):
    """Package layout for backward regressions:
    [1, observed_confounders, missing_confounders[:, :k-1]].

    earlier_missing_confounders is (m, k-1) and may have zero columns
    (giving [1, observed_confounders]).
    """
    return np.column_stack((np.ones(len(observed_confounders)), observed_confounders,
                            earlier_missing_confounders))
