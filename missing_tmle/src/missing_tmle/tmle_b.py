"""TMLE-B for multiple discrete exposure targets (Algorithm 2)."""

import numpy as np
from .model_dictionaries import AlwaysObserved
from .probability_helpers import (
    make_estimator, fit_pi_A, fit_pi_RA, fit_probability_model, predict_class_probability,
    resolve_estimators,
)
from .outcome_helpers import fit_eta_1, predict_T_1_initial
from .link_function_suites import (
    LOGISTIC_LINK_FUNCTION_SUITE, estimate_logistic_regression, resolve_regression,
    estimate_epsilon_brent, check_epsilon_solution, warn_inverse_link_boundaries,
)
from .influence_functions import influence_tmle_b, wald_inference


def fit_pi_RL(observed_confounders, missing_confounders, estimator='logistic'):
    """Fit TMLE-B's q confounder-observation models, one per missing_confounders column.

    For k = 1, ..., q, fit
        P(R_Lk = 1 | C_(k-1) = 1, observed_confounders, L_M1, ..., missing_confounders(k-1)),
    where C_0 = 1 and C_k indicates that the first k confounders are observed.
    The fitting rows are those with C_(k-1) = 1, and the response includes both
    observed and missing kth-confounder rows. Neither the current nor later
    confounders enter the predictors. A fresh model is built for each stage;
    supplied objects and inputs are unchanged. Empty fitting samples raise
    ValueError; other estimator errors propagate.

    Keyword arguments:
    observed_confounders -- (n, p) fully observed confounders; one confounder may be (n,).
    missing_confounders -- (n, q) partially missing confounders, np.nan where missing; one
        confounder may be (n,). The column order defines the stage order.
    estimator -- one registered name or model object with fit and
        predict_proba, reused for every stage, or a list of q such choices in
        missing_confounders column order (default 'logistic').

    Returns:
    models -- list of q fitted models in missing_confounders column order. Model k-1 is stage k:
        it predicts P(R_Lk = 1) from features [observed_confounders, missing_confounders[:, :k-1]]
        on rows with C_(k-1) = 1, and is AlwaysObserved when every such row has
        column k observed.
    """
    observed_confounders = np.asarray(observed_confounders, dtype=float)
    missing_confounders = np.asarray(missing_confounders, dtype=float)
    if observed_confounders.ndim == 1:
        observed_confounders = observed_confounders[:, None]
    if missing_confounders.ndim == 1:
        missing_confounders = missing_confounders[:, None]
    if (observed_confounders.ndim != 2 or missing_confounders.ndim != 2
            or len(observed_confounders) != len(missing_confounders) or len(observed_confounders) == 0):
        raise ValueError('observed_confounders and missing_confounders must be nonempty tables with equal row counts.')
    if not np.isfinite(observed_confounders).all():
        raise ValueError('observed_confounders must be fully observed and finite.')
    if np.isinf(missing_confounders).any():
        raise ValueError('Use np.nan for missing_confounders values, not infinity.')

    q = missing_confounders.shape[1]
    if isinstance(estimator, list):
        if len(estimator) != q:
            raise ValueError(f'estimator must contain one choice per missing_confounders column ({q}); got {len(estimator)}.')
        choices = estimator
    else:
        choices = [estimator] * q

    each_confounder_observed = ~np.isnan(missing_confounders)
    eligible = np.ones(len(missing_confounders), dtype=bool)
    models = []
    for k in range(q):
        if not eligible.any():
            raise ValueError(f'No subjects have all confounders preceding stage {k + 1} observed.')
        observed = each_confounder_observed[eligible, k]
        if observed.all():
            model = AlwaysObserved()
        else:
            X = np.column_stack((observed_confounders[eligible], missing_confounders[eligible, :k]))
            model = fit_probability_model(make_estimator(choices[k]), X, observed,
                                          f'pi_RL stage {k + 1}')
        models.append(model)
        eligible = eligible & each_confounder_observed[:, k]
    return models


def target_T_q(outcome, exposure, confounders, observed_confounders, missing_confounders,
               complete_case, all_confounders_observed, target_exposures, models, T_q_initial,
               link_function_suite, tolerance=None, residual_tolerance=1e-8):
    """Step 3: solve one fluctuation per target and update T_q where all of confounders is observed.

    For target a_j the fluctuation is fitted only on complete cases with
    exposure = a_j, with offset g(T_q_initial) and weight
    1 / (pi_A * pi_RA * prod_k pi_RLk); each pi_RLk sees observed_confounders and only the
    preceding missing_confounders columns. It then updates every row with all confounders
    observed, including rows with exposure missing or different from a_j; other rows
    remain NaN.

    Keyword arguments:
    outcome -- (n,) outcome.
    exposure -- (n,) exposure, np.nan where missing.
    confounders -- (n, p+q) all confounders [observed_confounders, missing_confounders].
    observed_confounders -- (n, p) fully observed confounders.
    missing_confounders -- (n, q) partially missing confounders in stage order.
    complete_case -- (n,) boolean complete-case mask: exposure observed and
        observed_through_stage[:, q].
    all_confounders_observed -- (n,) boolean mask observed_through_stage[:, q] of rows with all
        confounders observed; the rows updated.
    target_exposures -- (J,) target exposure values.
    models -- fitted pi models; pi_RL is the list of q stage models.
    T_q_initial -- (n, J) initial predictions from predict_T_1_initial, filled
        on all_confounders_observed.
    link_function_suite -- resolved link function suite; uses g, g_inverse and
        estimate_epsilon.
    tolerance -- absolute tolerance on each epsilon, passed to the solver;
        None lets the built-in solvers use 1e-8 (default None).
    residual_tolerance -- bound on each weighted-mean equation error
        (default 1e-8).

    Returns:
    epsilon_q -- (J,) fluctuation for each target, in the order of target_exposures.
    T_q_updated -- (n, J) targeted predictions, filled on all_confounders_observed and NaN
        elsewhere.
    diagnostics -- list of J dictionaries from check_epsilon_solution.
    """
    if len(models['pi_RL']) != missing_confounders.shape[1]:
        raise ValueError('There must be one fitted pi_RL model per missing_confounders column.')
    epsilon_q = np.empty(len(target_exposures))
    T_q_updated = np.full_like(T_q_initial, np.nan)
    diagnostics = []

    for j, target_exposure in enumerate(target_exposures):
        selected = complete_case & (exposure == target_exposure)
        if not selected.any():
            raise ValueError(f'No complete cases for target {target_exposure!r}.')
        pi_A = predict_class_probability(models['pi_A'], confounders[selected], target_exposure)
        pi_RA = predict_class_probability(models['pi_RA'], confounders[selected], True)
        denominator = pi_A * pi_RA
        for k, model in enumerate(models['pi_RL']):
            X = np.column_stack((observed_confounders[selected], missing_confounders[selected, :k]))
            denominator *= predict_class_probability(model, X, True)
        if np.any(denominator == 0):
            raise ValueError('Targeting probability product underflowed to zero.')
        with np.errstate(over='ignore'):
            weights = 1 / denominator
        if not np.isfinite(weights).all():
            raise ValueError('Targeting weights must be finite; inverse probabilities overflowed.')

        all_offsets = link_function_suite['g'](T_q_initial[all_confounders_observed, j])
        if not np.isfinite(all_offsets).all():
            raise ValueError('Initial predictions must have finite link values; no clipping is applied.')
        offset = link_function_suite['g'](T_q_initial[selected, j])
        weighted_y_sum = np.sum(weights * outcome[selected])
        epsilon_q[j] = link_function_suite['estimate_epsilon'](
            weighted_y_sum, offset, weights, link_function_suite['g_inverse'],
            tolerance=tolerance,
        )
        diagnostics.append(check_epsilon_solution(
            weighted_y_sum, offset, weights, epsilon_q[j],
            link_function_suite['g_inverse'], tolerance, residual_tolerance,
        ))

        T_q_updated[all_confounders_observed, j] = link_function_suite['g_inverse'](
            all_offsets + epsilon_q[j]
        )
        if not np.isfinite(T_q_updated[all_confounders_observed, j]).all():
            raise ValueError('The inverse link overflowed or produced nonfinite T_q predictions.')
        warn_inverse_link_boundaries(
            T_q_updated[all_confounders_observed, j], link_function_suite['g_inverse'],
            f'T_q update for exposure {target_exposure!r}',
        )
    return epsilon_q, T_q_updated, diagnostics


def fit_T_k_minus_1(T_k_updated, observed_confounders, missing_confounders, observed_through_stage,
                    k, estimate_regression):
    """Step 4(A): regress the updated T_k on [1, observed_confounders, missing_confounders[:, :k-1]]
    to start stage k-1.

    One model is fitted per target on rows with the first k confounders
    observed (observed_through_stage[:, k]).

    Keyword arguments:
    T_k_updated -- (n, J) targeted stage-k predictions, finite on observed_through_stage[:, k].
    observed_confounders -- (n, p) fully observed confounders.
    missing_confounders -- (n, q) partially missing confounders in stage order.
    observed_through_stage -- (n, q+1) boolean cumulative masks; column k marks rows with the
        first k confounders observed.
    k -- the stage whose updated predictions are regressed, 1, ..., q.
    estimate_regression -- resolved fitting function (X, y) returning a model
        whose predict(X) gives means.

    Returns:
    eta_previous -- list of J fitted stage k-1 models, one per target.
    T_previous_initial -- (n, J) initial stage k-1 predictions on the fitting
        sample observed_through_stage[:, k] and NaN elsewhere. target_T_k_minus_1 evaluates
        eta_previous on observed_through_stage[:, k-1] and returns the updated predictions there.
    """
    if not 1 <= k <= missing_confounders.shape[1]:
        raise ValueError('k must be between 1 and the number of missing_confounders columns.')
    selected = observed_through_stage[:, k]
    if not selected.any():
        raise ValueError(f'No subjects have the first {k} confounders observed.')
    if not np.isfinite(T_k_updated[selected]).all():
        raise ValueError('Updated pseudo-outcomes must be finite on the fitting sample.')
    X = np.column_stack((
        np.ones(selected.sum()), observed_confounders[selected],
        missing_confounders[selected, :k-1],
    ))
    eta_previous = []
    T_previous_initial = np.full_like(T_k_updated, np.nan)
    for j in range(T_k_updated.shape[1]):
        model = estimate_regression(X, T_k_updated[selected, j])
        eta_previous.append(model)
        T_previous_initial[selected, j] = model.predict(X)
    return eta_previous, T_previous_initial


def target_T_k_minus_1(T_k_updated, T_previous_initial, eta_previous,
                       observed_confounders, missing_confounders, observed_through_stage, k, models,
                       link_function_suite,
                       tolerance=None, residual_tolerance=1e-8):
    """Step 4(B): target T_(k-1), fitting on C_k and predicting on C_(k-1).

    The fluctuation uses the updated T_k as the response, offset
    g(T_previous_initial) and weight 1 / prod_{h=1}^k pi_RLh. No exposure
    probability or exposure-observation factor enters. The stage k-1 models
    are then evaluated, and updated, on every row with the first k-1
    confounders observed.

    Keyword arguments:
    T_k_updated -- (n, J) targeted stage-k predictions, finite on observed_through_stage[:, k].
    T_previous_initial -- (n, J) initial stage k-1 predictions from
        fit_T_k_minus_1, filled on observed_through_stage[:, k].
    eta_previous -- list of J fitted stage k-1 models from fit_T_k_minus_1.
    observed_confounders -- (n, p) fully observed confounders.
    missing_confounders -- (n, q) partially missing confounders in stage order.
    observed_through_stage -- (n, q+1) boolean cumulative masks.
    k -- the stage whose updated predictions are the response, 1, ..., q.
    models -- fitted pi models; pi_RL must hold all q stage models, of which
        the first k are used.
    link_function_suite -- resolved link function suite; uses g, g_inverse and
        estimate_epsilon.
    tolerance -- absolute tolerance on each epsilon, passed to the solver;
        None lets the built-in solvers use 1e-8 (default None).
    residual_tolerance -- bound on each weighted-mean equation error
        (default 1e-8).

    Returns:
    nu_previous -- (J,) fluctuation for each target column.
    T_previous_updated -- (n, J) targeted stage k-1 predictions, filled on
        observed_through_stage[:, k-1] and NaN elsewhere.
    diagnostics -- list of J dictionaries from check_epsilon_solution.
    """
    if not 1 <= k <= missing_confounders.shape[1]:
        raise ValueError('k must be between 1 and the number of missing_confounders columns.')
    if len(models['pi_RL']) != missing_confounders.shape[1]:
        raise ValueError('There must be one fitted pi_RL model per missing_confounders column.')
    selected = observed_through_stage[:, k]
    predict_on = observed_through_stage[:, k-1]
    if not selected.any():
        raise ValueError(f'No subjects have the first {k} confounders observed.')
    if not np.isfinite(T_k_updated[selected]).all():
        raise ValueError('Updated pseudo-outcomes must be finite on the fitting sample.')

    denominator = np.ones(selected.sum())
    for h in range(k):
        X = np.column_stack((observed_confounders[selected], missing_confounders[selected, :h]))
        denominator *= predict_class_probability(models['pi_RL'][h], X, True)
    if np.any(denominator == 0):
        raise ValueError('Targeting probability product underflowed to zero.')
    with np.errstate(over='ignore'):
        weights = 1 / denominator
    if not np.isfinite(weights).all():
        raise ValueError('Targeting weights must be finite; inverse probabilities overflowed.')

    X_predict = np.column_stack((
        np.ones(predict_on.sum()), observed_confounders[predict_on],
        missing_confounders[predict_on, :k-1],
    ))
    nu_previous = np.empty(len(eta_previous))
    T_previous_updated = np.full_like(T_previous_initial, np.nan)
    diagnostics = []
    for j, model in enumerate(eta_previous):
        offset = link_function_suite['g'](T_previous_initial[selected, j])
        all_offsets = link_function_suite['g'](model.predict(X_predict))
        if not np.isfinite(offset).all() or not np.isfinite(all_offsets).all():
            raise ValueError('Initial predictions must have finite link values; no clipping is applied.')
        weighted_outcome_sum = np.sum(weights * T_k_updated[selected, j])
        nu_previous[j] = link_function_suite['estimate_epsilon'](
            weighted_outcome_sum, offset, weights, link_function_suite['g_inverse'],
            tolerance=tolerance,
        )
        diagnostics.append(check_epsilon_solution(
            weighted_outcome_sum, offset, weights, nu_previous[j],
            link_function_suite['g_inverse'], tolerance, residual_tolerance,
        ))
        T_previous_updated[predict_on, j] = link_function_suite['g_inverse'](
            all_offsets + nu_previous[j]
        )
        if not np.isfinite(T_previous_updated[predict_on, j]).all():
            raise ValueError('The inverse link overflowed or produced nonfinite backward predictions.')
        warn_inverse_link_boundaries(
            T_previous_updated[predict_on, j], link_function_suite['g_inverse'],
            f'T_{k-1} update for target column {j}',
        )
    return nu_previous, T_previous_updated, diagnostics


def TMLEB(outcome, exposure, observed_confounders, missing_confounders, target_exposures,
          estimators=None, link_function_suite=None,
          tolerance=None, return_intermediates=False, residual_tolerance=1e-8,
          return_inference=False, ci_level=0.95, probability_bound=None):
    """Estimate E(Y^a) for each requested exposure with TMLE-B (Algorithm 2).

    Inputs follow TMLEA, but the missing_confounders columns define an ordered sequence of q
    partially observed confounders. each_confounder_observed has shape (n, q), with
    each_confounder_observed[:, k-1] marking rows where column k alone is observed;
    observed_through_stage has shape (n, q+1), with column 0 all True and column k marking rows
    where the first k columns are all observed. complete_case selects complete exposure and
    confounder rows.

    Step 2 fits one outcome model on complete_case, then predicts T_q_initial for each
    target wherever observed_through_stage[:, q] is True, including rows with missing exposure. Step
    3 targets these predictions with one epsilon per target and weights from
    pi_A, pi_RA and all q pi_RL models. Step 4 is a backward loop over
    k = q, ..., 1, alternating regression (A) and targeting (B); each A step
    uses the preceding updated predictions, and B expands predictions from C_k
    to C_(k-1). Step 5 averages the final T_0 predictions over all subjects.

    Keyword arguments:
    outcome -- (n,) outcome, fully observed and finite.
    exposure -- (n,) exposure, np.nan where missing.
    observed_confounders -- (n, p) fully observed confounders; one confounder may be (n,).
    missing_confounders -- (n, q) partially missing confounders, np.nan where missing; the
        column order is the stage order. One confounder may be (n,).
    target_exposures -- (J,) distinct target exposure values, or a single value; each must
        occur among complete cases. Results follow this order.
    estimators -- dictionary with any of the keys pi_A, pi_RA, pi_RL, eta_1 and
        eta_0, as in TMLEA. pi_RL may be one name or model, refitted
        independently for all q stages, or a list of q names or models in missing_confounders
        column order. eta_0 takes what link_function_suite's estimate_eta_0
        takes, including a list of q choices. Omitted keys use logistic
        models, regardless of q (default None).
    link_function_suite -- dictionary as in TMLEA; estimate_eta_1 takes
        precedence over regression for the outcome model. estimate_eta_0
        optionally overrides the backward regressions: one name, model or
        fitting function for every backward stage, or a list of q such choices,
        where entry r estimates T_r for r = 0, ..., q-1 (so the list is used in
        reverse order). Entries may mix names and model objects; omitted
        overrides use regression. Supplied model objects are copied for every
        fit, including separate fits for each target. Backward regressions must
        accept fractional pseudo-outcomes and predict means. The default
        logistic outcome estimator requires binary outcome (default None).
    tolerance -- absolute tolerance on each epsilon, passed to the solver;
        None lets the built-in solvers use 1e-8 (default None).
    return_intermediates -- return a dictionary with the fitting state as well
        as the estimates (default False).
    residual_tolerance -- bound on the weighted-mean equation error checked
        after every solve (default 1e-8).
    return_inference -- return a dictionary with Wald inference (default
        False).
    ci_level -- confidence level of the Wald intervals (default 0.95).
    probability_bound -- as in TMLEA (default None).

    Returns:
    estimates -- by default, a (J,) array in the order of target_exposures, the mean of
        T_0_updated over all subjects.
    With return_inference=True, a dictionary with estimates, se, ci_lower,
        ci_upper, ci_level, influence and a, as in TMLEA.
    With return_intermediates=True, a dictionary with all of those keys and
        targeting_diagnostics: step_3 (one diagnostic per target) and step_4
            (a dictionary keyed by the updated stage r, one diagnostic per
            target);
        models: the fitted pi models, with pi_RL the list of q stage models;
        eta_1: the fitted outcome model;
        T_q_initial, T_q_updated: (n, J) step 2 and step 3 predictions, NaN
            outside C_q;
        epsilon_q: (J,) step 3 fluctuations;
        eta_backward: dictionary from stage r = 0, ..., q-1 to its list of J
            backward models;
        nu_backward: dictionary from stage r = 0, ..., q-1 to its (J,)
            fluctuations;
        T_initial: dictionary from stage r = 0, ..., q to (n, J) initial
            predictions; stage q is filled on C_q and stage r < q on C_(r+1),
            the sample its regression was fitted on, and NaN elsewhere;
        T_updated: dictionary from stage r = 0, ..., q to (n, J) targeted
            predictions, filled on C_r and NaN elsewhere;
        T_0_initial, T_0_updated: T_initial[0] and T_updated[0]; T_0_updated
            is filled for every subject;
        link_function_suite: a copy of the resolved suite, with estimate_eta_0
            the list of q backward fitting functions.
    """
    outcome = np.asarray(outcome, dtype=float)
    exposure = np.asarray(exposure, dtype=float)
    observed_confounders = np.asarray(observed_confounders, dtype=float)
    missing_confounders = np.asarray(missing_confounders, dtype=float)
    estimator_choices, link_function_suite = resolve_estimators(
        estimators, link_function_suite, probability_bound)
    target_exposures = np.atleast_1d(np.asarray(target_exposures))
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

    if link_function_suite is None:
        link_function_suite = LOGISTIC_LINK_FUNCTION_SUITE.copy()
    if not isinstance(link_function_suite, dict):
        raise TypeError('link_function_suite must be a dictionary.')
    link_function_suite = link_function_suite.copy()
    link_function_suite.setdefault('estimate_epsilon', estimate_epsilon_brent)
    link_function_suite['estimate_eta_1'] = resolve_regression(link_function_suite, 'estimate_eta_1')
    q = missing_confounders.shape[1]
    backward_choices = link_function_suite.get('estimate_eta_0', link_function_suite.get('regression'))
    if isinstance(backward_choices, list):
        if len(backward_choices) != q:
            raise ValueError(f'estimate_eta_0 must contain one choice per backward stage ({q}).')
    else:
        backward_choices = [backward_choices] * q
    backward_regressions = [
        resolve_regression({'estimate_eta_0': choice}, 'estimate_eta_0')
        for choice in backward_choices
    ]
    link_function_suite['estimate_eta_0'] = backward_regressions
    for name in ('g', 'g_inverse', 'estimate_epsilon'):
        if not callable(link_function_suite.get(name)):
            raise ValueError(f'link_function_suite must provide callable {name!r}.')
    if (link_function_suite['estimate_eta_1'] is estimate_logistic_regression
            and not np.isin(outcome, [0, 1]).all()):
        raise ValueError('The default logistic outcome estimator requires binary outcome.')

    exposure_observed = ~np.isnan(exposure)
    each_confounder_observed = ~np.isnan(missing_confounders)
    observed_through_stage = np.column_stack((
        np.ones(len(outcome), dtype=bool),
        np.logical_and.accumulate(each_confounder_observed, axis=1),
    ))
    complete_case = exposure_observed & observed_through_stage[:, -1]
    confounders = np.column_stack((observed_confounders, missing_confounders))
    if not np.isin(target_exposures, exposure[complete_case]).all():
        raise ValueError('Each requested target must occur among complete cases.')


    models = {
        'pi_A': fit_pi_A(exposure, confounders, complete_case, estimator_choices['pi_A']),
        'pi_RA': fit_pi_RA(exposure_observed, confounders, observed_through_stage[:, -1],
                           estimator_choices['pi_RA']),
        'pi_RL': fit_pi_RL(observed_confounders, missing_confounders, estimator_choices['pi_RL']),
    }

    # Step 2: one complete-case outcome fit, with predictions for each target.
    eta_1 = fit_eta_1(outcome, exposure, confounders, complete_case, link_function_suite)
    T_q_initial = predict_T_1_initial(eta_1, confounders, observed_through_stage[:, -1],
                                      target_exposures)

    # Step 3: target the outcome predictions with sequential observation weights.
    epsilon_q, T_q_updated, diagnostics_q = target_T_q(
        outcome, exposure, confounders, observed_confounders, missing_confounders, complete_case,
        observed_through_stage[:, -1], target_exposures, models, T_q_initial,
        link_function_suite, tolerance, residual_tolerance,
    )

    # Step 4: alternate exposure and B, feeding each updated stage into the next fit.
    eta_backward = {}
    T_initial = {q: T_q_initial}
    T_updated = {q: T_q_updated}
    nu_backward = {}
    diagnostics_backward = {}
    for k in range(q, 0, -1):
        eta_backward[k-1], T_initial[k-1] = fit_T_k_minus_1(
            T_updated[k], observed_confounders, missing_confounders, observed_through_stage, k,
            backward_regressions[k-1],
        )
        nu_backward[k-1], T_updated[k-1], diagnostics_backward[k-1] = target_T_k_minus_1(
            T_updated[k], T_initial[k-1], eta_backward[k-1],
            observed_confounders, missing_confounders, observed_through_stage, k, models,
            link_function_suite,
            tolerance, residual_tolerance,
        )

    # Step 5: empirical average of the final predictions over all subjects.
    estimates = T_updated[0].mean(axis=0)
    if not (return_intermediates or return_inference):
        return estimates

    inference = wald_inference(estimates, influence_tmle_b(
        outcome, exposure, observed_confounders, missing_confounders, target_exposures, models,
        T_updated, estimates,
    ), ci_level)
    if not return_intermediates:
        return dict(inference, target_exposures=target_exposures.copy())

    return {
        **inference,
        'estimates': estimates,
        'targeting_diagnostics': {'step_3': diagnostics_q, 'step_4': diagnostics_backward},
        'target_exposures': target_exposures.copy(),
        'models': models,
        'eta_1': eta_1,
        'T_q_initial': T_q_initial,
        'epsilon_q': epsilon_q,
        'T_q_updated': T_q_updated,
        'eta_backward': eta_backward,
        'T_initial': T_initial,
        'nu_backward': nu_backward,
        'T_updated': T_updated,
        'T_0_initial': T_initial[0],
        'T_0_updated': T_updated[0],
        'link_function_suite': link_function_suite.copy(),
    }
