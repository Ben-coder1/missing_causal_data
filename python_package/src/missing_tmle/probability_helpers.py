"""Probability-estimator construction and fits shared by TMLE-A and TMLE-B."""

import numpy as np
from .model_dictionaries import AlwaysObserved, ESTIMATORS, copy_estimator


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


def add_note(error, note):
    """Attach context to an exception without changing its type or message."""
    if hasattr(error, 'add_note'):      # Python 3.11 and later
        error.add_note(note)


def fit_probability_model(model, X, y, name):
    """Fit a pi model; if fitting fails, note which model and what data it saw.

    The estimator's own exception propagates unchanged, with a note giving
    the model name, the number of rows and feature columns, and the class
    counts. Small or one-class training sets (for example inside a
    cross-fitting fold, or inside a GridSearchCV's own folds) are the usual cause.
    """
    try:
        model.fit(X, y)
    except Exception as error:
        values, counts = np.unique(y, return_counts=True)
        class_counts = ', '.join(f'{value!r}: {count}' for value, count in zip(values.tolist(), counts.tolist()))
        add_note(error, f'While fitting {name} on {len(y)} rows and {X.shape[1]} feature '
                        f'columns, with class counts {{{class_counts}}}.')
        raise
    return model


def fit_pi_A(A, L, R, estimator):
    """Fit P(A = a | L, R = 1) on complete cases, for all exposure classes."""
    return fit_probability_model(make_estimator(estimator), L[R], A[R], 'pi_A')


def fit_pi_RA(R_A, L, R_L, estimator):
    """Fit P(R_A = 1 | L, R_L = 1) on subjects with observed confounders.

    For TMLE-B, R_L is the cumulative mask for all ordered confounders.
    """
    if R_L.any() and R_A[R_L].all():
        return AlwaysObserved()
    return fit_probability_model(make_estimator(estimator), L[R_L], R_A[R_L], 'pi_RA')


def predict_class_probability(model, X, value):
    """Select a probability by its class label, not its column position."""
    column = np.flatnonzero(model.classes_ == value)
    if column.size != 1:
        raise ValueError(f'The fitted probability model has no class {value!r}.')
    probabilities = model.predict_proba(X)[:, column[0]]
    if (not np.isfinite(probabilities).all()
            or np.any((probabilities <= 0) | (probabilities > 1))):
        raise ValueError('Targeting requires predicted probabilities in (0, 1]; no clipping is applied.')
    return probabilities
