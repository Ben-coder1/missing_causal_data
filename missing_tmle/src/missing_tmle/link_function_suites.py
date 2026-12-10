"""Link functions and compatible initial outcome estimators."""

from scipy.special import expit, logit
from scipy.optimize import bisect, brentq
import numpy as np
import statsmodels.api as sm
import warnings
from .model_dictionaries import copy_estimator


def estimate_logistic_regression(X, outcome):
    """Fit a logistic mean model for binary or fractional responses in [0, 1].

    With fractional pseudo-outcomes this solves the binomial quasi-score rather
    than classifying response labels, so it serves both the outcome model and the backward
    regressions.

    Keyword arguments:
    X -- (n_fit, d) design matrix that already includes the intercept column.
    outcome -- (n_fit,) finite responses in [0, 1].

    Returns:
    model -- fitted statsmodels GLM results with a binomial family; its
        predict(X) gives means on the outcome scale, not link values (extreme
        predictors can round them to 0 or 1).
    """
    if not np.isfinite(outcome).all() or np.any((outcome < 0) | (outcome > 1)):
        raise ValueError('Logistic regression responses must be finite and in [0, 1].')
    return sm.GLM(outcome, X, family=sm.families.Binomial()).fit()


# Keep the original function name available for existing custom suites.
estimate_logistic_eta_1 = estimate_logistic_regression

REGRESSIONS = {'logistic': estimate_logistic_regression}


def resolve_regression(link_function_suite, name):
    """Turn a suite's regression choice for one stage into a fitting function (X, y).

    A stage-specific entry (such as estimate_outcome_model) overrides the shared
    regression entry.

    Keyword arguments:
    link_function_suite -- link function suite dictionary, as supplied by the
        user.
    name -- the stage-specific key to look up first, 'estimate_outcome_model' or
        'estimate_backward_model'.

    Returns:
    fit -- a function fit(X, y) returning a fitted model with predict(X).
        Checked in this order: a registered name ('logistic') maps to its
        function; an object with callable fit and predict (even if itself
        callable) is wrapped so that each call fits a fresh copy; any other
        callable is returned as supplied, without checking its output. Raises
        ValueError for an unknown name or an unusable choice.
    """
    regression = link_function_suite.get(name, link_function_suite.get('regression'))
    if isinstance(regression, str):
        if regression not in REGRESSIONS:
            raise ValueError(f'Unknown regression {regression!r}. Choices: {list(REGRESSIONS)}')
        regression = REGRESSIONS[regression]
    if callable(getattr(regression, 'fit', None)) and callable(getattr(regression, 'predict', None)):
        def fit_model(X, outcome):
            model = copy_estimator(regression)
            model.fit(X, outcome)
            return model
        return fit_model
    if not callable(regression):
        raise ValueError(f'Provide regression or {name} as a name, fitting function, or model.')
    return regression


def warn_inverse_link_boundaries(predictions, inverse_link, context):
    """Warn when updated predictions round to a boundary of the inverse link.

    Nonfinite checks cannot catch finite boundary rounding: expit giving
    exactly 0 or 1, or exp underflowing to 0. Only final predictions are
    checked, not trial points during root bracketing, where saturation is
    normal. No predictions are clipped.

    Keyword arguments:
    predictions -- array of updated predictions on the outcome-mean scale.
    inverse_link -- the suite's inverse link; only expit and np.exp are checked.
    context -- label naming the update in the warning, such as
        'T_1 update for exposure 1'.

    Returns:
    None; a RuntimeWarning is issued when a boundary value is found.
    """
    if inverse_link is expit and np.any((predictions == 0) | (predictions == 1)):
        warnings.warn(
            f'{context}: logistic inverse-link predictions rounded to exactly '
            '0 or 1. Extreme link values can cause this; applying logit to '
            'these predictions gives infinity.',
            RuntimeWarning, stacklevel=2,
        )
    elif inverse_link is np.exp and np.any(predictions == 0):
        warnings.warn(
            f'{context}: exponential inverse-link predictions underflowed to '
            'zero. Applying the log link to them gives negative infinity.',
            RuntimeWarning, stacklevel=2,
        )


def _solve_fluctuation(weighted_outcome_sum, offset, weights, inverse_link, tolerance, solver):
    """Numerically solve sum(weights * inverse_link(offset + fluctuation)) = weighted_outcome_sum
    for the fluctuation.

    Assumes a continuous, increasing inverse link. Both the weights and k are
    rescaled, first by the largest weight and then by the sum of the rescaled
    weights, which preserves the root. fluctuation = 0 is checked first; then up to
    60 brackets are tried, starting at [-1, 1] and doubling in width each time.

    Keyword arguments:
    weighted_outcome_sum -- finite scalar weighted-sum target, sum(weights * response) over the
        fitting rows.
    offset -- (n_fit,) finite initial predictions on the link scale.
    weights -- (n_fit,) finite positive weights.
    inverse_link -- the inverse link function.
    tolerance -- absolute error allowed in fluctuation (plus SciPy's floating-point
        relative tolerance), not in the residual sum; None uses 1e-8.
    solver -- SciPy root finder with signature (f, a, b, xtol, maxiter), such
        as brentq or bisect.

    Returns:
    fluctuation -- scalar fluctuation on the link scale. Raises ValueError when no
        finite root exists (for expit, unless 0 < weighted_outcome_sum < sum(weights)) or none can
        be bracketed.
    """
    if tolerance is None:
        tolerance = 1e-8
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('tolerance must be positive and finite.')
    weighted_outcome_sum = np.asarray(weighted_outcome_sum, dtype=float)
    offset = np.asarray(offset, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if weighted_outcome_sum.ndim != 0 or not np.isfinite(weighted_outcome_sum):
        raise ValueError('weighted_outcome_sum must be a finite scalar weighted-sum target.')
    if offset.ndim != 1 or offset.size == 0 or weights.shape != offset.shape:
        raise ValueError('offset and weights must be nonempty 1D arrays of equal length.')
    if not (np.isfinite(offset).all()
            and np.isfinite(weights).all() and (weights > 0).all()):
        raise ValueError('The solver needs finite offsets and finite positive weights.')
    weight_scale = weights.max()
    weights = weights / weight_scale
    scaled_weight_sum = weights.sum()
    target = (float(weighted_outcome_sum) / weight_scale) / scaled_weight_sum
    weights = weights / scaled_weight_sum
    if not np.isfinite(target):
        raise ValueError('The normalized weighted-sum target is not finite.')
    if inverse_link is expit and not 0 < target < 1:
        raise ValueError('No finite logistic fluctuation exists unless 0 < weighted_outcome_sum < sum(weights).')

    def weighted_sum_difference(fluctuation):
        difference = np.sum(weights * inverse_link(offset + fluctuation)) - target
        if not np.isfinite(difference):
            raise ValueError('The inverse link produced a nonfinite weighted-sum difference.')
        return difference

    if weighted_sum_difference(0.0) == 0:
        return 0.0
    bound = 1.0
    for _ in range(60):
        lower_difference = weighted_sum_difference(-bound)
        upper_difference = weighted_sum_difference(bound)
        if lower_difference == 0:
            return -bound
        if upper_difference == 0:
            return bound
        if lower_difference < 0 and upper_difference > 0:
            return solver(weighted_sum_difference, -bound, bound,
                          xtol=tolerance, maxiter=300)
        bound *= 2
    raise ValueError('Could not bracket a finite targeting solution.')


def estimate_fluctuation_bisection(weighted_outcome_sum, offset, weights, inverse_link,
                                   tolerance=None):
    """Solve for the fluctuation by bisection.

    An explicitly selectable alternative to the Brent default; pass it as the
    suite's estimate_fluctuation.

    Keyword arguments:
    weighted_outcome_sum -- finite scalar weighted-sum target, sum(weights * response) over the
        fitting rows; the targeting steps build it.
    offset -- (n_fit,) finite initial predictions on the link scale.
    weights -- (n_fit,) finite positive weights.
    inverse_link -- the inverse link function, continuous and increasing.
    tolerance -- absolute error allowed in fluctuation; None uses 1e-8
        (default None).

    Returns:
    fluctuation -- scalar fluctuation on the link scale solving
        sum(weights * inverse_link(offset + fluctuation)) = weighted_outcome_sum.
    """
    return _solve_fluctuation(weighted_outcome_sum, offset, weights, inverse_link, tolerance,
                              bisect)


def estimate_fluctuation_brent(weighted_outcome_sum, offset, weights, inverse_link, tolerance=None):
    """Solve for the fluctuation by Brent's method (the default solver).

    Used when a link function suite supplies no estimate_fluctuation.

    Keyword arguments:
    weighted_outcome_sum -- finite scalar weighted-sum target, sum(weights * response) over the
        fitting rows; the targeting steps build it.
    offset -- (n_fit,) finite initial predictions on the link scale.
    weights -- (n_fit,) finite positive weights.
    inverse_link -- the inverse link function, continuous and increasing.
    tolerance -- absolute error allowed in fluctuation; None uses 1e-8
        (default None).

    Returns:
    fluctuation -- scalar fluctuation on the link scale solving
        sum(weights * inverse_link(offset + fluctuation)) = weighted_outcome_sum.
    """
    return _solve_fluctuation(weighted_outcome_sum, offset, weights, inverse_link, tolerance,
                              brentq)


def estimate_logistic_fluctuation(weighted_outcome_sum, offset, weights, inverse_link,
                                  tolerance=None):
    """Solve for fluctuation by Brent's method; the default logistic suite's solver.

    It forwards the supplied inverse_link to estimate_fluctuation_brent. With the
    logistic inverse link a finite root needs 0 < weighted_outcome_sum < sum(weights).
    This is a numerical solver; it does not receive responses or fit a model.

    Keyword arguments:
    weighted_outcome_sum -- finite scalar weighted-sum target, sum(weights * response) over the
        fitting rows; the targeting steps build it.
    offset -- (n_fit,) finite initial predictions on the link scale.
    weights -- (n_fit,) finite positive weights.
    inverse_link -- the inverse link function, continuous and increasing.
    tolerance -- absolute error allowed in fluctuation; None uses 1e-8
        (default None).

    Returns:
    fluctuation -- scalar fluctuation on the link scale solving
        sum(weights * inverse_link(offset + fluctuation)) = weighted_outcome_sum.
    """
    return estimate_fluctuation_brent(weighted_outcome_sum, offset, weights, inverse_link,
                                      tolerance)


def check_fluctuation_solution(weighted_outcome_sum, offset, weights, fluctuation, inverse_link,
                               tolerance=None, residual_tolerance=1e-8):
    """Check a solved fluctuation against its equation, whichever solver produced it.

    Keyword arguments:
    weighted_outcome_sum -- scalar weighted-sum target the solve aimed for.
    offset -- (n_fit,) initial predictions on the link scale.
    weights -- (n_fit,) positive weights.
    fluctuation -- the solver's returned fluctuation.
    inverse_link -- the inverse link function.
    tolerance -- the solver's fluctuation tolerance, recorded in the diagnostic
        only; None records 1e-8 (default None).
    residual_tolerance -- largest allowed weighted-mean error
        |sum(w * inverse_link(offset + fluctuation)) - k| / sum(w), separate from the
        solver's fluctuation tolerance (default 1e-8).

    Returns:
    diagnostic -- dictionary with fluctuation_tolerance, residual_tolerance,
        weighted_mean_error (the achieved error) and converged (True). Raises
        ValueError unless residual_tolerance is finite and positive, fluctuation is
        a finite scalar, the offsets are finite and the inverse link gives
        finite predictions shaped like offset; raises RuntimeError when the
        error is nonfinite or exceeds residual_tolerance.
    """
    if not np.isfinite(residual_tolerance) or residual_tolerance <= 0:
        raise ValueError('residual_tolerance must be positive and finite.')
    if np.ndim(fluctuation) != 0 or not np.isfinite(fluctuation):
        raise ValueError('The fluctuation solver must return a finite scalar.')
    if not np.isfinite(offset).all():
        raise ValueError('Offsets must be finite to check the fluctuation solution.')
    with np.errstate(over='ignore', invalid='ignore'):
        predictions = np.asarray(inverse_link(offset + fluctuation))
    if predictions.shape != offset.shape or not np.isfinite(predictions).all():
        raise ValueError('The inverse link produced invalid or overflowing predictions.')
    scale = weights.max()
    scaled_weights = weights / scale
    normalized_weights = scaled_weights / scaled_weights.sum()
    difference = (
        np.sum(normalized_weights * predictions)
        - (weighted_outcome_sum / scale) / scaled_weights.sum()
    )
    error = abs(float(difference))
    if not np.isfinite(error) or error > residual_tolerance:
        raise RuntimeError(
            f'Fluctuation solution failed: weighted-mean error {error:.3g} '
            f'exceeds residual_tolerance={residual_tolerance:.3g}.'
        )
    return {
        'fluctuation_tolerance': 1e-8 if tolerance is None else tolerance,
        'residual_tolerance': residual_tolerance,
        'weighted_mean_error': error,
        'converged': True,
    }


LOGISTIC_LINK_FUNCTION_SUITE = {
    'link': logit,
    'inverse_link': expit,
    'regression': 'logistic',
    'estimate_fluctuation': estimate_logistic_fluctuation,
}
