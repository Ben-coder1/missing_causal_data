"""Probability-estimator construction and fits shared by TMLE-A and TMLE-B."""

import numpy as np
from .model_dictionaries import AlwaysObserved, ESTIMATORS, copy_estimator


def make_estimator(choice):
    """Build the probability estimator to fit from a registered name or a model.

    User objects are copied, so passing the same model for several pi models
    is safe. Fitted models must expose classes_.

    Keyword arguments:
    choice -- a name registered in model_dictionaries.ESTIMATORS (such as
        'logistic' or 'multinomial_logistic'), or a model object with fit and
        predict_proba, such as a scikit-learn classifier or Pipeline.

    Returns:
    model -- a fresh registered model, or a clone (scikit-learn objects,
        normally unfitted) or deep copy (other objects) of choice. Raises
        ValueError for an unknown name and TypeError when fit or predict_proba
        is missing.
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
    """Attach context to an exception without changing its type or message.

    When the exception has no add_note (Python before 3.11), this does
    nothing.

    Keyword arguments:
    error -- the exception being re-raised.
    note -- text to show under the exception's message.

    Returns:
    None; the note is added to error in place.
    """
    if hasattr(error, 'add_note'):      # Python 3.11 and later
        error.add_note(note)


def fit_probability_model(model, X, y, name):
    """Fit a pi model, noting which model and what data it saw if fitting fails.

    The estimator's own exception propagates unchanged, with (on Python 3.11
    and later) a note giving the
    model name, the number of rows and feature columns, and the class counts.
    Small or one-class training sets (for example inside a cross-fitting fold,
    or inside a GridSearchCV's own folds) are the usual cause.

    Keyword arguments:
    model -- estimator with fit and predict_proba, from make_estimator.
    X -- (n_fit, d) predictors for the fitting rows.
    y -- (n_fit,) class labels: exposure values for pi_A, or True/False
        observation indicators for pi_RA and pi_RL.
    name -- label used in the note, such as 'pi_A' or 'pi_RL stage 2'.

    Returns:
    model -- the same object, now fitted.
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
    """Fit the exposure model pi_A, P(A = a | L, R = 1), on complete cases.

    One model is fitted across the exposure classes present among complete
    cases (A[R]), so it serves every target in a.

    Keyword arguments:
    A -- (n,) exposure, np.nan where missing.
    L -- (n, p+q) all confounders [L_O, L_M], np.nan where missing.
    R -- (n,) boolean complete-case mask: A observed and every confounder
        observed. Only these rows are used.
    estimator -- registered name or model object with fit and predict_proba.

    Returns:
    pi_A -- fitted model whose predict_proba columns follow its classes_,
        the exposure values in A[R]; it predicts on rows with every confounder
        observed.
    """
    return fit_probability_model(make_estimator(estimator), L[R], A[R], 'pi_A')


def fit_pi_RA(R_A, L, R_L, estimator):
    """Fit the exposure-observation model pi_RA, P(R_A = 1 | L, R_L = 1).

    The model is fitted on subjects with every confounder observed. If there
    is at least one such subject and all of them have A observed,
    AlwaysObserved is returned instead and no model is fitted.

    Keyword arguments:
    R_A -- (n,) boolean mask of rows with A observed.
    L -- (n, p+q) all confounders [L_O, L_M], np.nan where missing.
    R_L -- (n,) boolean mask of rows with every confounder observed; for TMLE-B
        this is the last cumulative mask C_L[:, -1].
    estimator -- registered name or model object with fit and predict_proba.

    Returns:
    pi_RA -- model fitted to boolean observation labels (or AlwaysObserved),
        predicting from L; predict_class_probability finds class True by
        label.
    """
    if R_L.any() and R_A[R_L].all():
        return AlwaysObserved()
    return fit_probability_model(make_estimator(estimator), L[R_L], R_A[R_L], 'pi_RA')


def predict_class_probability(model, X, value):
    """Predict the probability of one class, found by its label rather than its column position.

    Keyword arguments:
    model -- fitted probability model exposing classes_ and predict_proba.
    X -- (n_rows, d) predictors laid out as when the model was fitted.
    value -- the class label whose probability is wanted, such as an exposure
        value a_j for pi_A or True for an observation model.

    Returns:
    probabilities -- (n_rows,) predicted probabilities of value. Raises
        ValueError if the model has no such class or any probability is
        nonfinite or outside (0, 1]; no clipping is applied.
    """
    column = np.flatnonzero(model.classes_ == value)
    if column.size != 1:
        raise ValueError(f'The fitted probability model has no class {value!r}.')
    probabilities = model.predict_proba(X)[:, column[0]]
    if (not np.isfinite(probabilities).all()
            or np.any((probabilities <= 0) | (probabilities > 1))):
        raise ValueError('Targeting requires predicted probabilities in (0, 1]; no clipping is applied.')
    return probabilities
