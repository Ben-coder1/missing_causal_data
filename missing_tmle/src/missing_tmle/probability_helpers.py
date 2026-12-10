"""Probability-estimator construction and fits shared by TMLE-A and TMLE-B."""

import numpy as np
from .model_dictionaries import (
    AlwaysObserved,
    DEFAULT_PROBABILITY_ESTIMATORS,
    ESTIMATORS,
    copy_estimator,
)

PROBABILITY_MODEL_KEYS = ('exposure', 'exposure_observed', 'confounder_observed')
REGRESSION_KEYS = {'outcome': 'estimate_outcome_model', 'backward': 'estimate_backward_model'}


def make_estimator(choice):
    """Build the probability estimator to fit from a registered name or a model.

    User objects are copied, so passing the same model for several probability models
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
    """Fit a probability model, noting which model and what data it saw if fitting fails.

    The estimator's own exception propagates unchanged, with (on Python 3.11
    and later) a note giving the
    model name, the number of rows and feature columns, and the class counts.
    Small or one-class training sets (for example inside a cross-fitting fold,
    or inside a GridSearchCV's own folds) are the usual cause.

    Keyword arguments:
    model -- estimator with fit and predict_proba, from make_estimator.
    X -- (n_fit, d) predictors for the fitting rows.
    y -- (n_fit,) class labels: exposure values for the exposure model, or True/False
        observation indicators for the exposure_observed and confounder_observed models.
    name -- label used in the note, such as 'exposure model' or 'confounder_observed model stage 2'.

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


def fit_exposure_model(exposure, confounders, complete_case, estimator):
    """Fit the exposure model, P(exposure = a | confounders, complete_case = 1), on complete
    cases.

    One model is fitted across the exposure classes present among complete
    cases (exposure[complete_case]), so it serves every target in a.

    Keyword arguments:
    exposure -- (n,) exposure, np.nan where missing.
    confounders -- (n, n_observed_confounders+n_missing_confounders) all confounders
        [observed_confounders, missing_confounders], np.nan where missing.
    complete_case -- (n,) boolean complete-case mask: exposure observed and every confounder
        observed. Only these rows are used.
    estimator -- registered name or model object with fit and predict_proba.

    Returns:
    exposure_model -- fitted model whose predict_proba columns follow its classes_,
        the exposure values in exposure[complete_case]; it predicts on rows with every confounder
        observed.
    """
    return fit_probability_model(make_estimator(estimator), confounders[complete_case],
                                 exposure[complete_case], 'exposure_model')


def fit_exposure_observed_model(exposure_observed, confounders, all_confounders_observed,
                                estimator):
    """Fit the exposure-observation model exposure_observed_probability,
    P(exposure_observed = 1 | confounders, all_confounders_observed = 1).

    The model is fitted on subjects with every confounder observed. If there
    is at least one such subject and all of them have exposure observed,
    AlwaysObserved is returned instead and no model is fitted.

    Keyword arguments:
    exposure_observed -- (n,) boolean mask of rows with exposure observed.
    confounders -- (n, n_observed_confounders+n_missing_confounders) all confounders
        [observed_confounders, missing_confounders], np.nan where missing.
    all_confounders_observed -- (n,) boolean mask of rows with every confounder observed; for TMLE-B
        this is the last cumulative mask observed_through_stage[:, -1].
    estimator -- registered name or model object with fit and predict_proba.

    Returns:
    exposure_observed_model -- model fitted to boolean observation labels (or AlwaysObserved),
        predicting from confounders; predict_class_probability finds class True by
        label.
    """
    if all_confounders_observed.any() and exposure_observed[all_confounders_observed].all():
        return AlwaysObserved()
    return fit_probability_model(make_estimator(estimator), confounders[all_confounders_observed],
                                 exposure_observed[all_confounders_observed],
                                 'exposure_observed_model')


def fit_confounder_observed_model(all_confounders_observed, observed_confounders, estimator):
    """Fit a confounder-observation indicator on the predictors for its eligible rows.

    In TMLE-A the indicator describes the whole confounder block. At a stage
    of CV-TMLE-B it describes observation through that stage, using the
    predictors and rows selected for that stage.
    """
    if all_confounders_observed.all():
        return AlwaysObserved()
    return fit_probability_model(make_estimator(estimator), observed_confounders,
                                 all_confounders_observed, 'confounder_observed_model')


def predict_class_probability(model, X, value):
    """Predict the probability of one class, found by its label rather than its column position.

    Keyword arguments:
    model -- fitted probability model exposing classes_ and predict_proba.
    X -- (n_rows, d) predictors laid out as when the model was fitted.
    value -- the class label whose probability is wanted, such as an exposure
        value a_j for the exposure model or True for an observation model.

    Returns:
    probabilities -- (n_rows,) predicted probabilities of value. Raises
        ValueError if the model has no such class or any probability is
        nonfinite or outside (0, 1]; no clipping is applied.
    """
    column = np.flatnonzero(model.classes_ == value)
    if column.size != 1:
        raise ValueError(f'The fitted probability model has no class {value!r}.')
    probabilities = model.predict_proba(X)[:, column[0]]
    check_probabilities(probabilities, allow_zero=False)
    return probabilities


def check_probabilities(probabilities, allow_zero):
    """Raise ValueError unless every probability is finite and in (0, 1], or [0, 1] with allow_zero.

    Keyword arguments:
    probabilities -- array of predicted probabilities, any shape.
    allow_zero -- whether 0 is allowed, as before clipping by BoundedClassifier.

    Returns:
    None; raises ValueError on the first invalid array.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    too_low = probabilities < 0 if allow_zero else probabilities <= 0
    if not np.isfinite(probabilities).all() or np.any(too_low | (probabilities > 1)):
        if allow_zero:
            raise ValueError('Predicted probabilities must be finite and in [0, 1] before '
                             'probability_bound clips them.')
        raise ValueError('Targeting requires predicted probabilities in (0, 1]; no clipping is applied.')


def inverse_targeting_weights(denominator):
    """Invert targeting probability products, rejecting zero products and nonfinite weights."""
    if np.any(denominator == 0):
        raise ValueError('Targeting probability product underflowed to zero.')
    with np.errstate(over='ignore'):
        weights = 1 / denominator
    if not np.isfinite(weights).all():
        raise ValueError('Targeting weights must be finite; inverse probabilities overflowed.')
    return weights


class BoundedClassifier:
    """A probability model whose predicted probabilities are clipped to [bound, 1 - bound].

    Used when probability_bound is set. The wrapped choice is built with
    make_estimator and fitted as usual; only predict_proba changes.

    Keyword arguments:
    estimator -- a registered name or a model object with fit and predict_proba.
    bound -- the clipping bound, with 0 < bound < 0.5.

    Returns:
    model -- an unfitted BoundedClassifier; after fit it exposes classes_ and
        the fitted wrapped model as estimator_.
    """

    def __init__(self, estimator, bound):
        self.estimator, self.bound = estimator, bound

    def fit(self, X, y):
        """Fit a fresh copy of the wrapped estimator.

        Keyword arguments:
        X -- (n_fit, d) predictors.
        y -- (n_fit,) class labels.

        Returns:
        self -- fitted, with classes_ from the wrapped model.
        """
        estimator = make_estimator(self.estimator)
        fitted = estimator.fit(X, y)
        self.estimator_ = estimator if fitted is None else fitted
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        """Return the wrapped model's probabilities clipped to [bound, 1 - bound].

        The wrapped model's probabilities are checked first: any nonfinite value
        or value outside [0, 1] raises ValueError rather than being clipped.
        With more than two classes, each clipped row is renormalized to sum to
        1, so values can then fall slightly below the bound.

        Keyword arguments:
        X -- (n_rows, d) predictors laid out as when the model was fitted.

        Returns:
        probabilities -- (n_rows, n_classes) clipped probabilities, columns
            following classes_.
        """
        probabilities = np.asarray(self.estimator_.predict_proba(X), dtype=float)
        check_probabilities(probabilities, allow_zero=True)
        probabilities = np.clip(probabilities, self.bound, 1 - self.bound)
        if probabilities.ndim == 2 and probabilities.shape[1] > 2:
            probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
        return probabilities


def resolve_estimators(estimators, link_function_suite, probability_bound=None):
    """Split the user's estimators into probability model choices and the link function suite.

    The outcome and backward regressions may be given in estimators as outcome and
    backward, or as estimate_outcome_model and estimate_backward_model in
    link_function_suite, but not in both places. With probability_bound, every probability model
    choice is wrapped in BoundedClassifier.

    Keyword arguments:
    estimators -- None or a dictionary with any of the keys exposure, exposure_observed,
        confounder_observed, outcome and backward.
    link_function_suite -- None or a link function suite dictionary.
    probability_bound -- None, or a number with 0 < bound < 0.5 (default None).

    Returns:
    probability_choices -- dictionary exposure, exposure_observed, confounder_observed of
        names or models, with defaults for omitted keys.
    link_function_suite -- a copy of the suite (LOGISTIC_LINK_FUNCTION_SUITE
        when None), with estimate_outcome_model and estimate_backward_model set from
        estimators when given there.
    """
    from .link_function_suites import LOGISTIC_LINK_FUNCTION_SUITE
    if estimators is None:
        estimators = {}
    if not isinstance(estimators, dict):
        raise TypeError('estimators must be a dictionary.')
    unknown = estimators.keys() - set(PROBABILITY_MODEL_KEYS) - set(REGRESSION_KEYS)
    if unknown:
        raise ValueError(f'Unknown estimator keys {sorted(unknown)}; use exposure, exposure_observed, confounder_observed, '
                         'outcome or backward.')
    if link_function_suite is None:
        link_function_suite = LOGISTIC_LINK_FUNCTION_SUITE
    if not isinstance(link_function_suite, dict):
        raise TypeError('link_function_suite must be a dictionary.')
    link_function_suite = link_function_suite.copy()
    for key, suite_key in REGRESSION_KEYS.items():
        if key in estimators:
            if suite_key in link_function_suite:
                raise ValueError(f'Give {key} in estimators or {suite_key} in '
                                 'link_function_suite, not both.')
            link_function_suite[suite_key] = estimators[key]
    probability_choices = DEFAULT_PROBABILITY_ESTIMATORS.copy()
    probability_choices.update(
        {key: estimators[key] for key in PROBABILITY_MODEL_KEYS if key in estimators}
    )
    if probability_bound is not None:
        if not (isinstance(probability_bound, (int, float, np.floating))
                and 0 < probability_bound < .5):
            raise ValueError('probability_bound must be None or a number in (0, 0.5).')
        probability_choices = {
            key: (
                [BoundedClassifier(c, float(probability_bound)) for c in choice]
                if isinstance(choice, list)
                else BoundedClassifier(choice, float(probability_bound))
            )
            for key, choice in probability_choices.items()
        }
    return probability_choices, link_function_suite
