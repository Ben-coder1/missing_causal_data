"""TMLE-A for multiple discrete exposure targets (Algorithm 1)."""

import numpy as np
from model_dictionaries import DEFAULT_PI_ESTIMATORS, make_estimator, AlwaysObserved
from link_function_suites import (
    LOGISTIC_LINK_FUNCTION_SUITE, estimate_epsilon_brent,
    estimate_logistic_regression, resolve_regression, check_epsilon_solution,
    warn_inverse_link_boundaries,
)


def fit_pi_A(A, L, R, estimator):
    """Fit P(A = a | L, R = 1) on complete cases, for all exposure classes."""
    model = make_estimator(estimator)
    model.fit(L[R], A[R])
    return model


def fit_pi_RA(R_A, L, R_L, estimator):
    """Fit P(R_A = 1 | L, R_L = 1) on subjects with observed confounders."""
    if R_L.any() and R_A[R_L].all():
        return AlwaysObserved()
    model = make_estimator(estimator)
    model.fit(L[R_L], R_A[R_L])
    return model


def fit_pi_RL(R_L, L_O, estimator):
    """Fit P(R_L = 1 | L_O) on all subjects."""
    if R_L.all():
        return AlwaysObserved()
    model = make_estimator(estimator)
    model.fit(L_O, R_L)
    return model


def fit_eta_1(Y, A, L, R, link_function_suite):
    """Fit the initial outcome model on complete cases using [1, A, L]."""
    X = np.column_stack((np.ones(R.sum()), A[R], L[R]))
    return link_function_suite['estimate_eta_1'](X, Y[R])


def predict_T_1_initial(eta_1, L, R_L, a):
    """Predict E(Y | A=a[j], L, R=1) wherever all confounders are observed."""
    T_1_initial = np.full((len(L), len(a)), np.nan)
    for j, a_value in enumerate(a):
        X = np.column_stack((
            np.ones(R_L.sum()),
            np.full(R_L.sum(), a_value),
            L[R_L],
        ))
        T_1_initial[R_L, j] = eta_1.predict(X)
    return T_1_initial


def fit_eta_0(T_1_updated, L_O, R_L, a, link_function_suite):
    """Regress updated T_1 on [1, L_O] among R_L == 1, once per target."""
    X = np.column_stack((np.ones(R_L.sum()), L_O[R_L]))
    eta_0 = []
    for j, a_value in enumerate(a):
        model = link_function_suite['estimate_eta_0'](X, T_1_updated[R_L, j])
        eta_0.append(model)
    return eta_0


def predict_T_0_initial(eta_0, L_O, R_L):
    """Step 4 predictions on its fitting sample; columns follow target order."""
    X = np.column_stack((np.ones(R_L.sum()), L_O[R_L]))
    T_0_initial = np.full((len(L_O), len(eta_0)), np.nan)
    for j, model in enumerate(eta_0):
        T_0_initial[R_L, j] = model.predict(X)
    return T_0_initial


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


def target_T_1(Y, A, L, L_O, R, R_L, a, models, T_1_initial,
               link_function_suite, tolerance=None, residual_tolerance=1e-8):
    """Estimate one epsilon per target and update predictions where R_L == 1."""
    epsilon_1 = np.empty(len(a))
    T_1_updated = np.full_like(T_1_initial, np.nan)
    diagnostics = []

    for j, a_value in enumerate(a):
        selected = R & (A == a_value)
        if not selected.any():
            raise ValueError(f'No complete cases for target {a_value!r}.')

        # Predictions are internal and evaluated only on eligible subjects.
        pi_A = predict_class_probability(models['pi_A'], L[selected], a_value)
        pi_RA = predict_class_probability(models['pi_RA'], L[selected], True)
        pi_RL = predict_class_probability(models['pi_RL'], L_O[selected], True)
        denominator = pi_A * pi_RA * pi_RL
        if np.any(denominator == 0):
            raise ValueError('Targeting probability product underflowed to zero.')
        weights = 1 / denominator
        offset = link_function_suite['g'](T_1_initial[selected, j])
        k = np.sum(weights * Y[selected])

        epsilon_1[j] = link_function_suite['estimate_epsilon'](
            k, offset, weights, link_function_suite['g_inverse'],
            tolerance=tolerance,
        )
        diagnostics.append(check_epsilon_solution(
            k, offset, weights, epsilon_1[j], link_function_suite['g_inverse'],
            tolerance, residual_tolerance,
        ))

        # Update everyone with observed L, even if A is missing or differs
        # from a_value. Missing confounder rows remain NaN.
        all_offsets = link_function_suite['g'](T_1_initial[R_L, j])
        if not np.isfinite(all_offsets).all():
            raise ValueError('Initial predictions must have finite link values; no clipping is applied.')
        T_1_updated[R_L, j] = link_function_suite['g_inverse'](
            all_offsets + epsilon_1[j]
        )
        if not np.isfinite(T_1_updated[R_L, j]).all():
            raise ValueError('The inverse link overflowed or produced nonfinite T_1 predictions.')
        warn_inverse_link_boundaries(
            T_1_updated[R_L, j], link_function_suite['g_inverse'],
            f'T_1 update for exposure {a_value!r}',
        )

    return epsilon_1, T_1_updated, diagnostics


def target_T_0(T_1_updated, T_0_initial, eta_0, L_O, R_L, models,
               link_function_suite, tolerance=None, residual_tolerance=1e-8):
    """Fit epsilon_0 on R_L == 1, then update T_0 for all subjects."""
    weights = 1 / predict_class_probability(models['pi_RL'], L_O[R_L], True)
    X_all = np.column_stack((np.ones(len(L_O)), L_O))
    epsilon_0 = np.empty(len(eta_0))
    T_0_updated = np.empty((len(L_O), len(eta_0)))
    diagnostics = []

    for j, model in enumerate(eta_0):
        offset = link_function_suite['g'](T_0_initial[R_L, j])
        k = np.sum(weights * T_1_updated[R_L, j])
        epsilon_0[j] = link_function_suite['estimate_epsilon'](
            k, offset, weights,
            link_function_suite['g_inverse'], tolerance=tolerance,
        )
        diagnostics.append(check_epsilon_solution(
            k, offset, weights, epsilon_0[j], link_function_suite['g_inverse'],
            tolerance, residual_tolerance,
        ))

        # L_O is fully observed, so the fitted regression can be evaluated
        # for everyone, including subjects whose L_M is missing.
        all_offsets = link_function_suite['g'](model.predict(X_all))
        if not np.isfinite(all_offsets).all():
            raise ValueError('Initial T_0 predictions must have finite link values; no clipping is applied.')
        T_0_updated[:, j] = link_function_suite['g_inverse'](
            all_offsets + epsilon_0[j]
        )
        if not np.isfinite(T_0_updated[:, j]).all():
            raise ValueError('The inverse link overflowed or produced nonfinite T_0 predictions.')
        warn_inverse_link_boundaries(
            T_0_updated[:, j], link_function_suite['g_inverse'],
            f'T_0 update for target column {j}',
        )

    return epsilon_0, T_0_updated, diagnostics


def TMLEA(Y, A, L_O, L_M, a, estimators=None, link_function_suite=None,
          tolerance=None, return_intermediates=False, residual_tolerance=1e-8):
    """Estimate E(Y^a) for each requested exposure using Algorithm 1.

    Y and A: arrays of shape (n,). L_O and L_M: numeric arrays of shape
    (n, p) and (n, q); single confounders may also be one-dimensional.
    Y and L_O must be fully observed. Missing A or L_M entries are np.nan.
    Categorical confounders must be encoded before calling this function.

    A may have multiple discrete levels. a is an array of requested targets,
    e.g. np.array([0, 2, 3]); it is preserved for later prediction steps.
    The exposure distribution is fitted once across all observed classes.

    estimators selects names OR model objects by pi_A, pi_RA, and pi_RL.
    Objects provide fit/predict_proba and expose classes_ after fitting.
    Supplied models are copied before fitting; omitted keys use defaults.
    Models use supplied features without added interactions.
    link_function_suite is a dictionary containing:
        g: the link function, mapping outcome means to the link scale.
        g_inverse: its inverse, mapping back to outcome means.
        regression: shared fitting function (X, Y), the name 'logistic', or
            a model object providing fit(X, Y) and predict(X).
            Returns a fitted model whose predict(X) returns conditional
            outcome MEANS, not link values. Must support fractional responses
            for step 4; ordinary classification APIs generally do not.
        estimate_eta_1, estimate_eta_0: optional stage-specific overrides
            (names, fitting functions, or models) taking precedence over regression.
        estimate_epsilon: optional numerical function (k, offset, weights,
            g_inverse, tolerance=None) solving sum(w * g_inverse(offset +
            epsilon)) = k. The targeting steps construct k internally.
            Returns a scalar intercept. Defaults
            to Brent's method for a continuous increasing inverse link.
    X has columns [intercept, A, L_O, L_M] for eta_1 and [intercept, L_O]
    for eta_0. Custom estimators must handle their stage's columns consistently
    during fit and predict, including any transformations.
    The default suite fits a logistic GLM for binary Y. It treats numeric A
    as a linear predictor; nominal exposure encoding or interactions can be
    supplied through a custom estimator that transforms X consistently.
    Both the default logistic suite and the fallback for a supplied suite
    without estimate_epsilon use Brent's method. A supplied solver takes
    precedence; bisection remains available as an explicit choice.
    tolerance controls the absolute root error in epsilon for the built-in
    solvers; None uses 1e-8.
    residual_tolerance (default 1e-8) independently bounds the absolute
    weighted-mean equation error after every solve, including custom solvers.
    Failed checks raise an error. With return_intermediates=True,
    targeting_diagnostics reports the achieved error and both tolerances
    for each stage and each target (in a order).
    Probabilities are used internally without clipping. Boundary predictions
    or the absence of a finite targeting solution raise explicit errors.

    Returns a one-dimensional array of estimates in the supplied order of a:
    estimates[j] = mean(T_0_updated[:, j]), averaging over ALL subjects.
    No probability predictions or fitted models are returned by default.
    Set return_intermediates=True to inspect the fitting state and estimates.
    T_1_initial has shape (n, len(a)); columns follow a and rows with missing
    confounders are NaN. T_1_updated has the same shape.
    T_0_initial also has shape (n, len(a)), with NaN outside R_L == 1.
    T_0_updated has shape (n, len(a)) and contains predictions for everyone.
    Estimator errors, such as a single training class, propagate directly.
    """
    Y = np.asarray(Y, dtype=float)
    A = np.asarray(A, dtype=float)
    L_O = np.asarray(L_O, dtype=float)
    L_M = np.asarray(L_M, dtype=float)
    a = np.asarray(a)

    if link_function_suite is None:
        link_function_suite = LOGISTIC_LINK_FUNCTION_SUITE.copy()
    if not isinstance(link_function_suite, dict):
        raise TypeError('link_function_suite must be a dictionary.')
    link_function_suite = link_function_suite.copy()
    link_function_suite.setdefault('estimate_epsilon', estimate_epsilon_brent)
    for name in ('estimate_eta_1', 'estimate_eta_0'):
        link_function_suite[name] = resolve_regression(link_function_suite, name)
    for name in ('g', 'g_inverse', 'estimate_epsilon'):
        if not callable(link_function_suite.get(name)):
            raise ValueError(f'link_function_suite must provide callable {name!r}.')
    if (link_function_suite['estimate_eta_1'] is
            estimate_logistic_regression
            and not np.isin(Y, [0, 1]).all()):
        raise ValueError('The default logistic outcome estimator requires binary Y.')

    if L_O.ndim == 1:
        L_O = L_O[:, None]
    if L_M.ndim == 1:
        L_M = L_M[:, None]

    if Y.ndim != 1 or A.shape != Y.shape or len(Y) == 0:
        raise ValueError('Y and A must be nonempty 1D arrays of equal length.')
    if (L_O.ndim != 2 or L_M.ndim != 2
            or len(L_O) != len(Y) or len(L_M) != len(Y)):
        raise ValueError('L_O and L_M must have one row per subject.')
    if not np.isfinite(Y).all() or not np.isfinite(L_O).all():
        raise ValueError('Y and L_O must be fully observed and finite.')
    if np.isinf(A).any() or np.isinf(L_M).any():
        raise ValueError('Use np.nan for missing values, not infinity.')
    if a.ndim != 1 or a.size == 0 or np.unique(a).size != a.size:
        raise ValueError('a must be a nonempty 1D array of distinct targets.')

    R_A = ~np.isnan(A)
    R_L = ~np.isnan(L_M).any(axis=1)
    R = R_A & R_L
    L = np.column_stack((L_O, L_M))

    if not np.isin(a, A[R]).all():
        raise ValueError('Each requested target must occur among complete cases.')

    estimator_choices = DEFAULT_PI_ESTIMATORS.copy()
    if estimators is not None:
        if not isinstance(estimators, dict):
            raise TypeError('estimators must be a dictionary.')
        if estimators.keys() - estimator_choices.keys():
            raise ValueError('Estimator keys must be pi_A, pi_RA, or pi_RL.')
        estimator_choices.update(estimators)

    models = {
        'pi_A': fit_pi_A(A, L, R, estimator_choices['pi_A']),
        'pi_RA': fit_pi_RA(R_A, L, R_L, estimator_choices['pi_RA']),
        'pi_RL': fit_pi_RL(R_L, L_O, estimator_choices['pi_RL']),
    }
    eta_1 = fit_eta_1(Y, A, L, R, link_function_suite)
    T_1_initial = predict_T_1_initial(eta_1, L, R_L, a)
    epsilon_1, T_1_updated, diagnostics_1 = target_T_1(
        Y, A, L, L_O, R, R_L, a, models, T_1_initial,
        link_function_suite, tolerance, residual_tolerance,
    )
    eta_0 = fit_eta_0(T_1_updated, L_O, R_L, a, link_function_suite)
    T_0_initial = predict_T_0_initial(eta_0, L_O, R_L)
    epsilon_0, T_0_updated, diagnostics_0 = target_T_0(
        T_1_updated, T_0_initial, eta_0, L_O, R_L, models,
        link_function_suite, tolerance, residual_tolerance,
    )

    # Step 6: empirical average of the final predictions over all subjects.
    estimates = T_0_updated.mean(axis=0)
    if not return_intermediates:
        return estimates

    return {
        'estimates': estimates,
        'targeting_diagnostics': {'step_3': diagnostics_1, 'step_5': diagnostics_0},
        'a': a.copy(),
        'models': models,
        'eta_1': eta_1,
        'T_1_initial': T_1_initial,
        'epsilon_1': epsilon_1,
        'T_1_updated': T_1_updated,
        'eta_0': eta_0,
        'T_0_initial': T_0_initial,
        'epsilon_0': epsilon_0,
        'T_0_updated': T_0_updated,
        'link_function_suite': link_function_suite.copy(),
    }
