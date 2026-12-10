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


def fit_pi_RL(all_confounders_observed, observed_confounders, estimator):
    """Fit the confounder-observation model pi_RL,
    P(all_confounders_observed = 1 | observed_confounders), on all subjects.

    If every subject is observed, AlwaysObserved is returned instead and no
    model is fitted. CVTMLEB reuses this function for each of its stages, with
    other indicators and predictors.

    Keyword arguments:
    all_confounders_observed -- (n,) boolean mask of rows with every missing_confounders column
        observed (the response).
    observed_confounders -- (n, n_observed_confounders) fully observed confounders (the predictors).
    estimator -- registered name or model object with fit and predict_proba.

    Returns:
    pi_RL -- model fitted to boolean observation labels (or AlwaysObserved),
        predicting from observed_confounders; predict_class_probability finds class True by
        label.
    """
    if all_confounders_observed.all():
        return AlwaysObserved()
    return fit_probability_model(make_estimator(estimator), observed_confounders,
                                 all_confounders_observed, 'pi_RL')


def fit_eta_0(T_1_updated, observed_confounders, all_confounders_observed, target_exposures,
              link_function_suite):
    """Step 4: regress the updated T_1 on [1, observed_confounders] among rows with
    all_confounders_observed = 1, once per target.

    Keyword arguments:
    T_1_updated -- (n, n_targets) targeted step 3 predictions, filled where all_confounders_observed
        is
        True.
    observed_confounders -- (n, n_observed_confounders) fully observed confounders.
    all_confounders_observed -- (n,) boolean mask of rows with every missing_confounders column
        observed; the fitting sample.
    target_exposures -- (n_targets,) target exposure values; only their number is used.
    link_function_suite -- resolved link function suite; its estimate_eta_0
        fitting function (X, y) is called.

    Returns:
    eta_0 -- list of n_targets fitted models, one per target in the order of target_exposures, each
        predicting E(T_1_updated | observed_confounders, all_confounders_observed = 1) from
        [1, observed_confounders].
    """
    X = np.column_stack((np.ones(all_confounders_observed.sum()),
                         observed_confounders[all_confounders_observed]))
    eta_0 = []
    for target_index, target_exposure in enumerate(target_exposures):
        model = link_function_suite['estimate_eta_0'](X,
                                                      T_1_updated[all_confounders_observed, target_index])
        eta_0.append(model)
    return eta_0


def predict_T_0_initial(eta_0, observed_confounders, all_confounders_observed):
    """Step 4: predict from each eta_0 model on its fitting sample.

    Keyword arguments:
    eta_0 -- list of n_targets fitted models from fit_eta_0.
    observed_confounders -- (n, n_observed_confounders) fully observed confounders.
    all_confounders_observed -- (n,) boolean mask of rows with every missing_confounders column
        observed.

    Returns:
    T_0_initial -- (n, n_targets) initial stage 0 predictions; column j comes from
        eta_0[j], filled on the all_confounders_observed rows and NaN elsewhere.
    """
    X = np.column_stack((np.ones(all_confounders_observed.sum()),
                         observed_confounders[all_confounders_observed]))
    T_0_initial = np.full((len(observed_confounders), len(eta_0)), np.nan)
    for target_index, model in enumerate(eta_0):
        T_0_initial[all_confounders_observed, target_index] = model.predict(X)
    return T_0_initial


def target_T_1(outcome, exposure, confounders, observed_confounders, complete_case,
               all_confounders_observed, target_exposures, models, T_1_initial,
               link_function_suite, tolerance=None, residual_tolerance=1e-8):
    """Step 3: solve one fluctuation per target and update T_1 where all_confounders_observed = 1.

    For target a_j the fluctuation is fitted on complete cases with exposure = a_j,
    with offset g(T_1_initial) and weight 1 / (pi_A pi_RA pi_RL). It then
    updates every row with observed confounders, even if exposure is missing or
    differs from a_j; rows with missing confounders remain NaN.

    Keyword arguments:
    outcome -- (n,) outcome.
    exposure -- (n,) exposure, np.nan where missing.
    confounders -- (n, n_observed_confounders+n_missing_confounders) all confounders
        [observed_confounders, missing_confounders].
    observed_confounders -- (n, n_observed_confounders) fully observed confounders, the predictors
        of pi_RL.
    complete_case -- (n,) boolean complete-case mask: exposure and every confounder observed.
    all_confounders_observed -- (n,) boolean mask of rows with every missing_confounders column
        observed.
    target_exposures -- (n_targets,) target exposure values.
    models -- fitted pi models with keys pi_A, pi_RA and pi_RL.
    T_1_initial -- (n, n_targets) initial predictions from predict_T_1_initial,
        filled on all_confounders_observed.
    link_function_suite -- resolved link function suite; uses g, g_inverse and
        estimate_epsilon.
    tolerance -- absolute tolerance on each epsilon, passed to the solver;
        None lets the built-in solvers use 1e-8 (default None).
    residual_tolerance -- bound on each weighted-mean equation error
        (default 1e-8).

    Returns:
    epsilon_1 -- (n_targets,) fluctuation for each target, in the order of target_exposures.
    T_1_updated -- (n, n_targets) targeted predictions, filled on all_confounders_observed and NaN
        elsewhere.
    diagnostics -- list of n_targets dictionaries from check_epsilon_solution.
    """
    epsilon_1 = np.empty(len(target_exposures))
    T_1_updated = np.full_like(T_1_initial, np.nan)
    diagnostics = []

    for target_index, target_exposure in enumerate(target_exposures):
        selected = complete_case & (exposure == target_exposure)
        if not selected.any():
            raise ValueError(f'No complete cases for target {target_exposure!r}.')

        # Predictions are internal and evaluated only on eligible subjects.
        pi_A = predict_class_probability(models['pi_A'], confounders[selected], target_exposure)
        pi_RA = predict_class_probability(models['pi_RA'], confounders[selected], True)
        pi_RL = predict_class_probability(models['pi_RL'], observed_confounders[selected], True)
        denominator = pi_A * pi_RA * pi_RL
        if np.any(denominator == 0):
            raise ValueError('Targeting probability product underflowed to zero.')
        weights = 1 / denominator
        offset = link_function_suite['g'](T_1_initial[selected, target_index])
        k = np.sum(weights * outcome[selected])

        epsilon_1[target_index] = link_function_suite['estimate_epsilon'](
            k, offset, weights, link_function_suite['g_inverse'],
            tolerance=tolerance,
        )
        diagnostics.append(check_epsilon_solution(
            k, offset, weights, epsilon_1[target_index], link_function_suite['g_inverse'],
            tolerance, residual_tolerance,
        ))

        # Update everyone with observed confounders, even if exposure is missing or differs
        # from target_exposure. Missing confounder rows remain NaN.
        all_offsets = link_function_suite['g'](T_1_initial[all_confounders_observed, target_index])
        if not np.isfinite(all_offsets).all():
            raise ValueError('Initial predictions must have finite link values; no clipping is applied.')
        T_1_updated[all_confounders_observed, target_index] = link_function_suite['g_inverse'](
            all_offsets + epsilon_1[target_index]
        )
        if not np.isfinite(T_1_updated[all_confounders_observed, target_index]).all():
            raise ValueError('The inverse link overflowed or produced nonfinite T_1 predictions.')
        warn_inverse_link_boundaries(
            T_1_updated[all_confounders_observed, target_index], link_function_suite['g_inverse'],
            f'T_1 update for exposure {target_exposure!r}',
        )

    return epsilon_1, T_1_updated, diagnostics


def target_T_0(T_1_updated, T_0_initial, eta_0, observed_confounders, all_confounders_observed,
               models,
               link_function_suite, tolerance=None, residual_tolerance=1e-8):
    """Step 5: solve one fluctuation per target on all_confounders_observed = 1, then update T_0 for
    all subjects.

    The fluctuation is fitted on rows with observed confounders, with the
    updated T_1 as the response, offset g(T_0_initial) and weight 1 / pi_RL.
    Because observed_confounders is fully observed, eta_0 is then evaluated and updated for every
    subject, including those whose missing_confounders is missing.

    Keyword arguments:
    T_1_updated -- (n, n_targets) targeted step 3 predictions, filled on all_confounders_observed.
    T_0_initial -- (n, n_targets) initial stage 0 predictions, filled on all_confounders_observed.
    eta_0 -- list of n_targets fitted step 4 models, one per target.
    observed_confounders -- (n, n_observed_confounders) fully observed confounders.
    all_confounders_observed -- (n,) boolean mask of rows with every missing_confounders column
        observed.
    models -- fitted pi models; pi_RL is used.
    link_function_suite -- resolved link function suite; uses g, g_inverse and
        estimate_epsilon.
    tolerance -- absolute tolerance on each epsilon, passed to the solver;
        None lets the built-in solvers use 1e-8 (default None).
    residual_tolerance -- bound on each weighted-mean equation error
        (default 1e-8).

    Returns:
    epsilon_0 -- (n_targets,) fluctuation for each target column.
    T_0_updated -- (n, n_targets) targeted final predictions for every subject.
    diagnostics -- list of n_targets dictionaries from check_epsilon_solution.
    """
    weights = 1 / predict_class_probability(models['pi_RL'],
                                            observed_confounders[all_confounders_observed], True)
    X_all = np.column_stack((np.ones(len(observed_confounders)), observed_confounders))
    epsilon_0 = np.empty(len(eta_0))
    T_0_updated = np.empty((len(observed_confounders), len(eta_0)))
    diagnostics = []

    for target_index, model in enumerate(eta_0):
        offset = link_function_suite['g'](T_0_initial[all_confounders_observed, target_index])
        k = np.sum(weights * T_1_updated[all_confounders_observed, target_index])
        epsilon_0[target_index] = link_function_suite['estimate_epsilon'](
            k, offset, weights,
            link_function_suite['g_inverse'], tolerance=tolerance,
        )
        diagnostics.append(check_epsilon_solution(
            k, offset, weights, epsilon_0[target_index], link_function_suite['g_inverse'],
            tolerance, residual_tolerance,
        ))

        # observed_confounders is fully observed, so the fitted regression can be evaluated
        # for everyone, including subjects whose missing_confounders is missing.
        all_offsets = link_function_suite['g'](model.predict(X_all))
        if not np.isfinite(all_offsets).all():
            raise ValueError('Initial T_0 predictions must have finite link values; no clipping is applied.')
        T_0_updated[:, target_index] = link_function_suite['g_inverse'](
            all_offsets + epsilon_0[target_index]
        )
        if not np.isfinite(T_0_updated[:, target_index]).all():
            raise ValueError('The inverse link overflowed or produced nonfinite T_0 predictions.')
        warn_inverse_link_boundaries(
            T_0_updated[:, target_index], link_function_suite['g_inverse'],
            f'T_0 update for target column {target_index}',
        )

    return epsilon_0, T_0_updated, diagnostics


def TMLEA(outcome, exposure, observed_confounders, missing_confounders, target_exposures,
          estimators=None, link_function_suite=None,
          tolerance=None, return_intermediates=False, residual_tolerance=1e-8,
          return_inference=False, ci_level=0.95, probability_bound=None):
    """Estimate E(Y^a) for each requested exposure with TMLE-A (Algorithm 1).

    TMLE-A uses one observation indicator all_confounders_observed for missing_confounders, True
    when every missing_confounders column is observed. exposure may have multiple discrete levels;
    the exposure model is fitted once across the classes present among complete cases. Missing
    exposure or missing_confounders entries are np.nan; categorical confounders must be encoded
    first. Probabilities are
    used without clipping: a pi model prediction of 0 (or outside (0, 1]),
    nonfinite link values, or the absence of a finite targeting solution raise
    explicit errors, and updated predictions that round to the boundary of the
    inverse link (expit to 0 or 1, exp to 0) give a warning. Estimator errors, such as a
    single training class, propagate directly.

    The default suite fits a logistic GLM for binary outcome and treats numeric exposure as
    a linear predictor; nominal exposure encoding or interactions can be
    supplied through a custom estimator that transforms X consistently. The
    regressions see X with columns [1, exposure, observed_confounders, missing_confounders] for
    eta_1 and [1, observed_confounders] for eta_0, and must handle their columns consistently in fit
    and predict.

    Keyword arguments:
    outcome -- (n,) outcome, fully observed and finite.
    exposure -- (n,) exposure, np.nan where missing.
    observed_confounders -- (n, n_observed_confounders) fully observed confounders; one confounder
        may be (n,).
    missing_confounders -- (n, n_missing_confounders) partially missing confounders, np.nan where
        missing; one confounder may be (n,).
    target_exposures -- (n_targets,) distinct target exposure values, e.g. np.array([0, 2, 3]), or a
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
    estimates -- by default, a (n_targets,) array in the order of target_exposures, where
        estimates[j] = mean(T_0_updated[:, j]) over ALL subjects.
    With return_inference=True, a dictionary instead, with
        estimates: the (n_targets,) estimates;
        se: (n_targets,) standard errors, sd(influence) / sqrt(n);
        ci_lower, ci_upper: (n_targets,) Wald interval limits at ci_level;
        ci_level: the level used;
        influence: the (n, n_targets) efficient influence function at the targeted fit
            (see influence_functions.py); pass the dictionary to contrast for
            differences such as E(Y^1) - E(Y^0);
        a: a copy of the targets.
    With return_intermediates=True, a dictionary with all of those keys and
        targeting_diagnostics: {'step_3': ..., 'step_5': ...}, each a list of
            one solver diagnostic per target in the order of target_exposures (achieved error
            and tolerances);
        models: the fitted pi models pi_A, pi_RA and pi_RL;
        eta_1: the fitted outcome model;
        T_1_initial, T_1_updated: (n, n_targets) step 2 and step 3 predictions, NaN on
            rows with missing confounders;
        epsilon_1: (n_targets,) step 3 fluctuations;
        eta_0: list of n_targets step 4 models;
        T_0_initial: (n, n_targets) step 4 predictions, NaN outside all_confounders_observed = 1;
        epsilon_0: (n_targets,) step 5 fluctuations;
        T_0_updated: (n, n_targets) final predictions for every subject;
        link_function_suite: a copy of the resolved suite.
    """
    outcome = np.asarray(outcome, dtype=float)
    exposure = np.asarray(exposure, dtype=float)
    observed_confounders = np.asarray(observed_confounders, dtype=float)
    missing_confounders = np.asarray(missing_confounders, dtype=float)
    estimator_choices, link_function_suite = resolve_estimators(
        estimators, link_function_suite, probability_bound)
    target_exposures = np.atleast_1d(np.asarray(target_exposures))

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
            and not np.isin(outcome, [0, 1]).all()):
        raise ValueError('The default logistic outcome estimator requires binary outcome.')

    if observed_confounders.ndim == 1:
        observed_confounders = observed_confounders[:, None]
    if missing_confounders.ndim == 1:
        missing_confounders = missing_confounders[:, None]

    if outcome.ndim != 1 or exposure.shape != outcome.shape or len(outcome) == 0:
        raise ValueError('outcome and exposure must be nonempty 1D arrays of equal length.')
    if (observed_confounders.ndim != 2 or missing_confounders.ndim != 2
            or len(observed_confounders) != len(outcome) or len(missing_confounders) != len(outcome)):
        raise ValueError('observed_confounders and missing_confounders must have one row per subject.')
    if not np.isfinite(outcome).all() or not np.isfinite(observed_confounders).all():
        raise ValueError('outcome and observed_confounders must be fully observed and finite.')
    if np.isinf(exposure).any() or np.isinf(missing_confounders).any():
        raise ValueError('Use np.nan for missing values, not infinity.')
    if target_exposures.ndim != 1 or target_exposures.size == 0 or np.unique(target_exposures).size != target_exposures.size:
        raise ValueError('a must be a nonempty 1D array of distinct targets.')

    exposure_observed = ~np.isnan(exposure)
    all_confounders_observed = ~np.isnan(missing_confounders).any(axis=1)
    complete_case = exposure_observed & all_confounders_observed
    confounders = np.column_stack((observed_confounders, missing_confounders))

    if not np.isin(target_exposures, exposure[complete_case]).all():
        raise ValueError('Each requested target must occur among complete cases.')


    models = {
        'pi_A': fit_pi_A(exposure, confounders, complete_case, estimator_choices['pi_A']),
        'pi_RA': fit_pi_RA(exposure_observed, confounders, all_confounders_observed,
                           estimator_choices['pi_RA']),
        'pi_RL': fit_pi_RL(all_confounders_observed, observed_confounders,
                           estimator_choices['pi_RL']),
    }
    eta_1 = fit_eta_1(outcome, exposure, confounders, complete_case, link_function_suite)
    T_1_initial = predict_T_1_initial(eta_1, confounders, all_confounders_observed,
                                      target_exposures)
    epsilon_1, T_1_updated, diagnostics_1 = target_T_1(
        outcome, exposure, confounders, observed_confounders, complete_case,
        all_confounders_observed, target_exposures, models, T_1_initial,
        link_function_suite, tolerance, residual_tolerance,
    )
    eta_0 = fit_eta_0(T_1_updated, observed_confounders, all_confounders_observed, target_exposures,
                      link_function_suite)
    T_0_initial = predict_T_0_initial(eta_0, observed_confounders, all_confounders_observed)
    epsilon_0, T_0_updated, diagnostics_0 = target_T_0(
        T_1_updated, T_0_initial, eta_0, observed_confounders, all_confounders_observed, models,
        link_function_suite, tolerance, residual_tolerance,
    )

    # Step 6: empirical average of the final predictions over all subjects.
    estimates = T_0_updated.mean(axis=0)
    if not (return_intermediates or return_inference):
        return estimates

    inference = wald_inference(estimates, influence_tmle_a(
        outcome, exposure, observed_confounders, missing_confounders, target_exposures, models,
        T_1_updated, T_0_updated, estimates,
    ), ci_level)
    if not return_intermediates:
        return dict(inference, target_exposures=target_exposures.copy())

    return {
        **inference,
        'estimates': estimates,
        'targeting_diagnostics': {'step_3': diagnostics_1, 'step_5': diagnostics_0},
        'target_exposures': target_exposures.copy(),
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
