"""TMLE-A for multiple discrete exposure targets (Algorithm 1)."""

import numpy as np
from .model_dictionaries import AlwaysObserved
from .probability_helpers import (
    make_estimator, fit_pi_A, fit_pi_RA, fit_probability_model, predict_class_probability,
    resolve_estimators,
)
from .outcome_helpers import fit_eta_1, predict_T_1_initial
from .link_function_suites import (
    LOGISTIC_LINK_FUNCTION_SUITE, estimate_epsilon_brent,
    estimate_logistic_regression, resolve_regression, check_epsilon_solution,
    warn_inverse_link_boundaries,
)
from .influence_functions import influence_tmle_a, wald_inference


def fit_pi_RL(R_L, L_O, estimator):
    """Fit the confounder-observation model pi_RL, P(R_L = 1 | L_O), on all subjects.

    If every subject is observed, AlwaysObserved is returned instead and no
    model is fitted. CVTMLEB reuses this function for each of its stages, with
    other indicators and predictors.

    Keyword arguments:
    R_L -- (n,) boolean mask of rows with every L_M column observed (the
        response).
    L_O -- (n, p) fully observed confounders (the predictors).
    estimator -- registered name or model object with fit and predict_proba.

    Returns:
    pi_RL -- model fitted to boolean observation labels (or AlwaysObserved),
        predicting from L_O; predict_class_probability finds class True by
        label.
    """
    if R_L.all():
        return AlwaysObserved()
    return fit_probability_model(make_estimator(estimator), L_O, R_L, 'pi_RL')


def fit_eta_0(T_1_updated, L_O, R_L, a, link_function_suite):
    """Step 4: regress the updated T_1 on [1, L_O] among rows with R_L = 1, once per target.

    Keyword arguments:
    T_1_updated -- (n, J) targeted step 3 predictions, filled where R_L is True.
    L_O -- (n, p) fully observed confounders.
    R_L -- (n,) boolean mask of rows with every L_M column observed; the
        fitting sample.
    a -- (J,) target exposure values; only their number is used.
    link_function_suite -- resolved link function suite; its estimate_eta_0
        fitting function (X, y) is called.

    Returns:
    eta_0 -- list of J fitted models, one per target in the order of a, each
        predicting E(T_1_updated | L_O, R_L = 1) from [1, L_O].
    """
    X = np.column_stack((np.ones(R_L.sum()), L_O[R_L]))
    eta_0 = []
    for j, a_value in enumerate(a):
        model = link_function_suite['estimate_eta_0'](X, T_1_updated[R_L, j])
        eta_0.append(model)
    return eta_0


def predict_T_0_initial(eta_0, L_O, R_L):
    """Step 4: predict from each eta_0 model on its fitting sample.

    Keyword arguments:
    eta_0 -- list of J fitted models from fit_eta_0.
    L_O -- (n, p) fully observed confounders.
    R_L -- (n,) boolean mask of rows with every L_M column observed.

    Returns:
    T_0_initial -- (n, J) initial stage 0 predictions; column j comes from
        eta_0[j], filled on the R_L rows and NaN elsewhere.
    """
    X = np.column_stack((np.ones(R_L.sum()), L_O[R_L]))
    T_0_initial = np.full((len(L_O), len(eta_0)), np.nan)
    for j, model in enumerate(eta_0):
        T_0_initial[R_L, j] = model.predict(X)
    return T_0_initial


def target_T_1(Y, A, L, L_O, R, R_L, a, models, T_1_initial,
               link_function_suite, tolerance=None, residual_tolerance=1e-8):
    """Step 3: solve one fluctuation per target and update T_1 where R_L = 1.

    For target a_j the fluctuation is fitted on complete cases with A = a_j,
    with offset g(T_1_initial) and weight 1 / (pi_A pi_RA pi_RL). It then
    updates every row with observed confounders, even if A is missing or
    differs from a_j; rows with missing confounders remain NaN.

    Keyword arguments:
    Y -- (n,) outcome.
    A -- (n,) exposure, np.nan where missing.
    L -- (n, p+q) all confounders [L_O, L_M].
    L_O -- (n, p) fully observed confounders, the predictors of pi_RL.
    R -- (n,) boolean complete-case mask: A and every confounder observed.
    R_L -- (n,) boolean mask of rows with every L_M column observed.
    a -- (J,) target exposure values.
    models -- fitted pi models with keys pi_A, pi_RA and pi_RL.
    T_1_initial -- (n, J) initial predictions from predict_T_1_initial,
        filled on R_L.
    link_function_suite -- resolved link function suite; uses g, g_inverse and
        estimate_epsilon.
    tolerance -- absolute tolerance on each epsilon, passed to the solver;
        None lets the built-in solvers use 1e-8 (default None).
    residual_tolerance -- bound on each weighted-mean equation error
        (default 1e-8).

    Returns:
    epsilon_1 -- (J,) fluctuation for each target, in the order of a.
    T_1_updated -- (n, J) targeted predictions, filled on R_L and NaN elsewhere.
    diagnostics -- list of J dictionaries from check_epsilon_solution.
    """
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
    """Step 5: solve one fluctuation per target on R_L = 1, then update T_0 for all subjects.

    The fluctuation is fitted on rows with observed confounders, with the
    updated T_1 as the response, offset g(T_0_initial) and weight 1 / pi_RL.
    Because L_O is fully observed, eta_0 is then evaluated and updated for every
    subject, including those whose L_M is missing.

    Keyword arguments:
    T_1_updated -- (n, J) targeted step 3 predictions, filled on R_L.
    T_0_initial -- (n, J) initial stage 0 predictions, filled on R_L.
    eta_0 -- list of J fitted step 4 models, one per target.
    L_O -- (n, p) fully observed confounders.
    R_L -- (n,) boolean mask of rows with every L_M column observed.
    models -- fitted pi models; pi_RL is used.
    link_function_suite -- resolved link function suite; uses g, g_inverse and
        estimate_epsilon.
    tolerance -- absolute tolerance on each epsilon, passed to the solver;
        None lets the built-in solvers use 1e-8 (default None).
    residual_tolerance -- bound on each weighted-mean equation error
        (default 1e-8).

    Returns:
    epsilon_0 -- (J,) fluctuation for each target column.
    T_0_updated -- (n, J) targeted final predictions for every subject.
    diagnostics -- list of J dictionaries from check_epsilon_solution.
    """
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
          tolerance=None, return_intermediates=False, residual_tolerance=1e-8,
          return_inference=False, ci_level=0.95, probability_bound=None):
    """Estimate E(Y^a) for each requested exposure with TMLE-A (Algorithm 1).

    TMLE-A uses one observation indicator R_L for L_M, True when every L_M
    column is observed. A may have multiple discrete levels; the exposure model
    is fitted once across the classes present among complete cases. Missing A or L_M entries are
    np.nan; categorical confounders must be encoded first. Probabilities are
    used without clipping: a pi model prediction of 0 (or outside (0, 1]),
    nonfinite link values, or the absence of a finite targeting solution raise
    explicit errors, and updated predictions that round to the boundary of the
    inverse link (expit to 0 or 1, exp to 0) give a warning. Estimator errors, such as a
    single training class, propagate directly.

    The default suite fits a logistic GLM for binary Y and treats numeric A as
    a linear predictor; nominal exposure encoding or interactions can be
    supplied through a custom estimator that transforms X consistently. The
    regressions see X with columns [1, A, L_O, L_M] for eta_1 and [1, L_O] for
    eta_0, and must handle their columns consistently in fit and predict.

    Keyword arguments:
    Y -- (n,) outcome, fully observed and finite.
    A -- (n,) exposure, np.nan where missing.
    L_O -- (n, p) fully observed confounders; one confounder may be (n,).
    L_M -- (n, q) partially missing confounders, np.nan where missing; one
        confounder may be (n,).
    a -- (J,) distinct target exposure values, e.g. np.array([0, 2, 3]), or a
        single value such as 1; each must occur among complete cases. Results
        follow this order.
    estimators -- dictionary with any of the keys pi_A, pi_RA, pi_RL, eta_1 and
        eta_0. The pi models are each a registered name ('logistic',
        'multinomial_logistic') or a model object with fit and predict_proba
        that exposes classes_ after fitting. eta_1 (outcome) and eta_0
        (backward regression) take any choice that link_function_suite's
        estimate_eta_1 and estimate_eta_0 take; give each in one place only.
        Models are copied before fitting and use the supplied features without
        added interactions. Omitted keys use logistic models; None uses all
        the defaults (default None).
    link_function_suite -- dictionary with
        g: the link function, mapping outcome means to the link scale;
        g_inverse: its inverse, mapping back to outcome means;
        regression: the shared fitting function (X, y), the name 'logistic', or
            a model object with fit(X, y) and predict(X). The fitted model's
            predict(X) must return conditional outcome MEANS, not link values,
            and it must accept fractional responses for step 4 (ordinary
            classifiers generally do not);
        estimate_eta_1, estimate_eta_0: optional stage-specific overrides
            (names, fitting functions or models) taking precedence over
            regression;
        estimate_epsilon: optional solver (k, offset, weights, g_inverse,
            tolerance=None) returning the scalar epsilon that solves
            sum(weights * g_inverse(offset + epsilon)) = k; the targeting steps
            build k. Defaults to Brent's method, which needs a continuous,
            increasing inverse link; bisection is available as
            estimate_epsilon_bisection.
        None uses LOGISTIC_LINK_FUNCTION_SUITE (default None).
    tolerance -- absolute tolerance on each epsilon, passed to the solver;
        None lets the built-in solvers use 1e-8 (default None).
    return_intermediates -- return a dictionary with the fitting state as well
        as the estimates (default False).
    residual_tolerance -- bound on the weighted-mean equation error checked
        after every solve, including custom solvers; failed checks raise an
        error (default 1e-8).
    return_inference -- return a dictionary with Wald inference (default
        False).
    ci_level -- confidence level of the Wald intervals (default 0.95).
    probability_bound -- None, or a number b in (0, 0.5): every pi model's
        predicted probabilities are clipped to [b, 1 - b] before use, in
        targeting and in the influence function. With more than two classes
        (a multinomial pi_A), each clipped row is renormalized to sum to 1.
        Probabilities from the model are checked before clipping: nonfinite
        values or values outside [0, 1] still raise an error. Observation
        models for variables with nothing missing (probability exactly 1, see
        AlwaysObserved) are not clipped. None applies no clipping, so a
        probability of 0 raises an error (default None).

    Returns:
    estimates -- by default, a (J,) array in the order of a, where
        estimates[j] = mean(T_0_updated[:, j]) over ALL subjects.
    With return_inference=True, a dictionary instead, with
        estimates: the (J,) estimates;
        se: (J,) standard errors, sd(influence) / sqrt(n);
        ci_lower, ci_upper: (J,) Wald interval limits at ci_level;
        ci_level: the level used;
        influence: the (n, J) efficient influence function at the targeted fit
            (see influence_functions.py); pass the dictionary to contrast for
            differences such as E(Y^1) - E(Y^0);
        a: a copy of the targets.
    With return_intermediates=True, a dictionary with all of those keys and
        targeting_diagnostics: {'step_3': ..., 'step_5': ...}, each a list of
            one solver diagnostic per target in the order of a (achieved error
            and tolerances);
        models: the fitted pi models pi_A, pi_RA and pi_RL;
        eta_1: the fitted outcome model;
        T_1_initial, T_1_updated: (n, J) step 2 and step 3 predictions, NaN on
            rows with missing confounders;
        epsilon_1: (J,) step 3 fluctuations;
        eta_0: list of J step 4 models;
        T_0_initial: (n, J) step 4 predictions, NaN outside R_L = 1;
        epsilon_0: (J,) step 5 fluctuations;
        T_0_updated: (n, J) final predictions for every subject;
        link_function_suite: a copy of the resolved suite.
    """
    Y = np.asarray(Y, dtype=float)
    A = np.asarray(A, dtype=float)
    L_O = np.asarray(L_O, dtype=float)
    L_M = np.asarray(L_M, dtype=float)
    estimator_choices, link_function_suite = resolve_estimators(
        estimators, link_function_suite, probability_bound)
    a = np.atleast_1d(np.asarray(a))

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
    if not (return_intermediates or return_inference):
        return estimates

    inference = wald_inference(estimates, influence_tmle_a(
        Y, A, L_O, L_M, a, models, T_1_updated, T_0_updated, estimates,
    ), ci_level)
    if not return_intermediates:
        return dict(inference, a=a.copy())

    return {
        **inference,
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
