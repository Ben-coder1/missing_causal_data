"""Link functions and compatible initial outcome estimators."""

from scipy.special import expit, logit
from scipy.optimize import bisect, brentq
import numpy as np
import statsmodels.api as sm
import warnings
from .model_dictionaries import copy_estimator


def estimate_logistic_regression(X, Y):
    """Fit a logistic mean model for binary or fractional responses in [0, 1].

    X already includes an intercept. With fractional pseudo-outcomes this
    fits the binomial quasi-score, rather than classifying response labels.
    """
    if not np.isfinite(Y).all() or np.any((Y < 0) | (Y > 1)):
        raise ValueError('Logistic regression responses must be finite and in [0, 1].')
    return sm.GLM(Y, X, family=sm.families.Binomial()).fit()


# Keep the original function name available for existing custom suites.
estimate_logistic_eta_1 = estimate_logistic_regression

REGRESSIONS = {'logistic': estimate_logistic_regression}


def resolve_regression(link_function_suite, name):
    """A stage-specific choice overrides the shared regression choice."""
    regression = link_function_suite.get(name, link_function_suite.get('regression'))
    if isinstance(regression, str):
        if regression not in REGRESSIONS:
            raise ValueError(f'Unknown regression {regression!r}. Choices: {list(REGRESSIONS)}')
        regression = REGRESSIONS[regression]
    if callable(getattr(regression, 'fit', None)) and callable(getattr(regression, 'predict', None)):
        def fit_model(X, Y):
            model = copy_estimator(regression)
            model.fit(X, Y)
            return model
        return fit_model
    if not callable(regression):
        raise ValueError(f'Provide regression or {name} as a name, fitting function, or model.')
    return regression


def warn_inverse_link_boundaries(predictions, g_inverse, context):
    """Warn about finite boundary rounding that nonfinite checks cannot catch.

    Check final predictions rather than trial points during root bracketing,
    where saturation can occur normally. No predictions are clipped.
    """
    if g_inverse is expit and np.any((predictions == 0) | (predictions == 1)):
        warnings.warn(
            f'{context}: logistic inverse-link predictions rounded to exactly '
            '0 or 1. Extreme link values can cause this; applying logit to '
            'these predictions gives infinity.',
            RuntimeWarning, stacklevel=2,
        )
    elif g_inverse is np.exp and np.any(predictions == 0):
        warnings.warn(
            f'{context}: exponential inverse-link predictions underflowed to '
            'zero. Applying the log link to them gives negative infinity.',
            RuntimeWarning, stacklevel=2,
        )


def _solve_epsilon(k, offset, weights, g_inverse, tolerance, solver):
    """Numerically solve sum(w * g_inverse(offset + epsilon)) = k.

    Assumes a continuous, increasing inverse link. Tolerance bounds the
    absolute error in epsilon (plus SciPy's floating-point relative tolerance),
    not the unnormalized residual sum. The bracket starts at [-1, 1] and
    doubles up to 60 times. Both weights AND k are scaled to preserve the root.
    """
    if tolerance is None:
        tolerance = 1e-8
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('tolerance must be positive and finite.')
    k = np.asarray(k, dtype=float)
    offset = np.asarray(offset, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if k.ndim != 0 or not np.isfinite(k):
        raise ValueError('k must be a finite scalar weighted-sum target.')
    if offset.ndim != 1 or offset.size == 0 or weights.shape != offset.shape:
        raise ValueError('offset and weights must be nonempty 1D arrays of equal length.')
    if not (np.isfinite(offset).all()
            and np.isfinite(weights).all() and (weights > 0).all()):
        raise ValueError('The solver needs finite offsets and finite positive weights.')
    weight_scale = weights.max()
    weights = weights / weight_scale
    scaled_weight_sum = weights.sum()
    target = (float(k) / weight_scale) / scaled_weight_sum
    weights = weights / scaled_weight_sum
    if not np.isfinite(target):
        raise ValueError('The normalized weighted-sum target is not finite.')
    if g_inverse is expit and not 0 < target < 1:
        raise ValueError('No finite logistic epsilon exists unless 0 < k < sum(weights).')

    def weighted_sum_difference(epsilon):
        difference = np.sum(weights * g_inverse(offset + epsilon)) - target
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


def estimate_epsilon_bisection(k, offset, weights, g_inverse, tolerance=None):
    """Explicitly selectable bisection alternative to the Brent default.

    Uses bisection with absolute epsilon tolerance 1e-8 if none is supplied.
    The inverse link must be continuous and increasing.
    """
    return _solve_epsilon(k, offset, weights, g_inverse, tolerance, bisect)


def estimate_epsilon_brent(k, offset, weights, g_inverse, tolerance=None):
    """Default weighted-sum solver for a continuous increasing inverse link.

    Uses Brent's method with absolute epsilon tolerance 1e-8 if unspecified.
    """
    return _solve_epsilon(k, offset, weights, g_inverse, tolerance, brentq)


def estimate_logistic_epsilon(k, offset, weights, g_inverse, tolerance=None):
    """Match a weighted sum to k using Brent's method (tolerance 1e-8).

    For the logistic inverse link a finite root requires 0 < k < sum(weights).
    This is a numerical solver; it does not receive responses or fit a model.
    """
    return estimate_epsilon_brent(k, offset, weights, g_inverse, tolerance)


def check_epsilon_solution(k, offset, weights, epsilon, g_inverse,
                           tolerance=None, residual_tolerance=1e-8):
    """Check the numerical equation independently, including custom solvers.

    residual_tolerance bounds |sum(w * inverse(offset + epsilon)) - k| /
    sum(w). It is distinct from the solver's epsilon tolerance.
    """
    if not np.isfinite(residual_tolerance) or residual_tolerance <= 0:
        raise ValueError('residual_tolerance must be positive and finite.')
    if np.ndim(epsilon) != 0 or not np.isfinite(epsilon):
        raise ValueError('The epsilon solver must return a finite scalar.')
    if not np.isfinite(offset).all():
        raise ValueError('Offsets must be finite to check the epsilon solution.')
    with np.errstate(over='ignore', invalid='ignore'):
        predictions = np.asarray(g_inverse(offset + epsilon))
    if predictions.shape != offset.shape or not np.isfinite(predictions).all():
        raise ValueError('The inverse link produced invalid or overflowing predictions.')
    scale = weights.max()
    scaled_weights = weights / scale
    normalized_weights = scaled_weights / scaled_weights.sum()
    difference = np.sum(normalized_weights * predictions) - (k / scale) / scaled_weights.sum()
    error = abs(float(difference))
    if not np.isfinite(error) or error > residual_tolerance:
        raise RuntimeError(
            f'Epsilon solution failed: weighted-mean error {error:.3g} '
            f'exceeds residual_tolerance={residual_tolerance:.3g}.'
        )
    return {
        'epsilon_tolerance': 1e-8 if tolerance is None else tolerance,
        'residual_tolerance': residual_tolerance,
        'weighted_mean_error': error,
        'converged': True,
    }


LOGISTIC_LINK_FUNCTION_SUITE = {
    'g': logit,
    'g_inverse': expit,
    'regression': 'logistic',
    'estimate_epsilon': estimate_logistic_epsilon,
}
