"""TMLE-B for multiple discrete exposure targets (Algorithm 2)."""

import numpy as np
from .model_dictionaries import AlwaysObserved, DEFAULT_PI_ESTIMATORS
from .probability_helpers import (
    make_estimator, fit_pi_A, fit_pi_RA, fit_probability_model, predict_class_probability,
)
from .outcome_helpers import fit_eta_1, predict_T_1_initial
from .link_function_suites import (
    LOGISTIC_LINK_FUNCTION_SUITE, estimate_logistic_regression, resolve_regression,
    estimate_epsilon_brent, check_epsilon_solution, warn_inverse_link_boundaries,
)
from .influence_functions import influence_tmle_b, wald_inference


def fit_pi_RL(L_O, L_M, estimator='logistic'):
    """Fit q confounder-observation models using one method or a method list.

    L_O is fully observed, with shape (n, p). L_M has shape (n, q), uses
    np.nan for missing entries, and its column order defines the sequence.
    One-dimensional inputs represent a single confounder.

    For k = 1, ..., q, fit
        P(R_Lk = 1 | C_(k-1) = 1, L_O, L_M1, ..., L_M(k-1)),
    where C_0 = 1 and C_k indicates that the first k confounders are observed.
    The response includes both observed and missing kth-confounder rows.
    Neither the current nor later confounders enter the predictors.

    estimator is a registered name or fit/predict_proba model object reused
    for every stage, or a list of q such choices in L_M column order.
    A fresh model is constructed for each stage; supplied objects and inputs
    are unchanged. An always-observed stage returns AlwaysObserved instead.
    Return a list of q fitted models in L_M column order. Model k-1 expects
    features [L_O, L_M[:, :k-1]] when predicting eligible subjects.
    Empty fitting samples raise ValueError; other estimator errors propagate.
    """
    L_O = np.asarray(L_O, dtype=float)
    L_M = np.asarray(L_M, dtype=float)
    if L_O.ndim == 1:
        L_O = L_O[:, None]
    if L_M.ndim == 1:
        L_M = L_M[:, None]
    if (L_O.ndim != 2 or L_M.ndim != 2
            or len(L_O) != len(L_M) or len(L_O) == 0):
        raise ValueError('L_O and L_M must be nonempty tables with equal row counts.')
    if not np.isfinite(L_O).all():
        raise ValueError('L_O must be fully observed and finite.')
    if np.isinf(L_M).any():
        raise ValueError('Use np.nan for missing L_M values, not infinity.')

    q = L_M.shape[1]
    if isinstance(estimator, list):
        if len(estimator) != q:
            raise ValueError(f'estimator must contain one choice per L_M column ({q}); got {len(estimator)}.')
        choices = estimator
    else:
        choices = [estimator] * q

    R_L = ~np.isnan(L_M)
    eligible = np.ones(len(L_M), dtype=bool)
    models = []
    for k in range(q):
        if not eligible.any():
            raise ValueError(f'No subjects have all confounders preceding stage {k + 1} observed.')
        observed = R_L[eligible, k]
        if observed.all():
            model = AlwaysObserved()
        else:
            X = np.column_stack((L_O[eligible], L_M[eligible, :k]))
            model = fit_probability_model(make_estimator(choices[k]), X, observed,
                                          f'pi_RL stage {k + 1}')
        models.append(model)
        eligible = eligible & R_L[:, k]
    return models


def target_T_q(Y, A, L, L_O, L_M, R, observed_L, a, models, T_q_initial,
               link_function_suite, tolerance=None, residual_tolerance=1e-8):
    """Step 3: fit one epsilon per target and update where all L is observed.

    Epsilon is fitted only on complete cases with A equal to the target.
    Weights are 1 / (pi_A * pi_RA * product_k pi_RLk). Each pi_RLk sees
    L_O and only the preceding L_M columns. Updates include observed_L
    rows with missing or different A; other rows remain NaN.
    """
    if len(models['pi_RL']) != L_M.shape[1]:
        raise ValueError('There must be one fitted pi_RL model per L_M column.')
    epsilon_q = np.empty(len(a))
    T_q_updated = np.full_like(T_q_initial, np.nan)
    diagnostics = []

    for j, a_value in enumerate(a):
        selected = R & (A == a_value)
        if not selected.any():
            raise ValueError(f'No complete cases for target {a_value!r}.')
        pi_A = predict_class_probability(models['pi_A'], L[selected], a_value)
        pi_RA = predict_class_probability(models['pi_RA'], L[selected], True)
        denominator = pi_A * pi_RA
        for k, model in enumerate(models['pi_RL']):
            X = np.column_stack((L_O[selected], L_M[selected, :k]))
            denominator *= predict_class_probability(model, X, True)
        if np.any(denominator == 0):
            raise ValueError('Targeting probability product underflowed to zero.')
        with np.errstate(over='ignore'):
            weights = 1 / denominator
        if not np.isfinite(weights).all():
            raise ValueError('Targeting weights must be finite; inverse probabilities overflowed.')

        all_offsets = link_function_suite['g'](T_q_initial[observed_L, j])
        if not np.isfinite(all_offsets).all():
            raise ValueError('Initial predictions must have finite link values; no clipping is applied.')
        offset = link_function_suite['g'](T_q_initial[selected, j])
        weighted_y_sum = np.sum(weights * Y[selected])
        epsilon_q[j] = link_function_suite['estimate_epsilon'](
            weighted_y_sum, offset, weights, link_function_suite['g_inverse'],
            tolerance=tolerance,
        )
        diagnostics.append(check_epsilon_solution(
            weighted_y_sum, offset, weights, epsilon_q[j],
            link_function_suite['g_inverse'], tolerance, residual_tolerance,
        ))

        T_q_updated[observed_L, j] = link_function_suite['g_inverse'](
            all_offsets + epsilon_q[j]
        )
        if not np.isfinite(T_q_updated[observed_L, j]).all():
            raise ValueError('The inverse link overflowed or produced nonfinite T_q predictions.')
        warn_inverse_link_boundaries(
            T_q_updated[observed_L, j], link_function_suite['g_inverse'],
            f'T_q update for exposure {a_value!r}',
        )
    return epsilon_q, T_q_updated, diagnostics


def fit_T_k_minus_1(T_k_updated, L_O, L_M, C_L, k, estimate_regression):
    """Step 4(A): regress updated T_k on [1, L_O, L_M[:, :k-1]].

    Fit one model per exposure target on C_L[:, k]. estimate_regression is
    a resolved (X, y) fitting function. Return fitted models and initial
    predictions on that fitting sample; other prediction rows remain NaN.
    """
    if not 1 <= k <= L_M.shape[1]:
        raise ValueError('k must be between 1 and the number of L_M columns.')
    selected = C_L[:, k]
    if not selected.any():
        raise ValueError(f'No subjects have the first {k} confounders observed.')
    if not np.isfinite(T_k_updated[selected]).all():
        raise ValueError('Updated pseudo-outcomes must be finite on the fitting sample.')
    X = np.column_stack((
        np.ones(selected.sum()), L_O[selected], L_M[selected, :k-1],
    ))
    eta_previous = []
    T_previous_initial = np.full_like(T_k_updated, np.nan)
    for j in range(T_k_updated.shape[1]):
        model = estimate_regression(X, T_k_updated[selected, j])
        eta_previous.append(model)
        T_previous_initial[selected, j] = model.predict(X)
    return eta_previous, T_previous_initial


def target_T_k_minus_1(T_k_updated, T_previous_initial, eta_previous,
                       L_O, L_M, C_L, k, models, link_function_suite,
                       tolerance=None, residual_tolerance=1e-8):
    """Step 4(B): target T_(k-1), fitting on C_k and predicting on C_(k-1).

    Use updated T_k as the response and 1 / product_(h=1)^k pi_RLh as the
    weight. No exposure probability or exposure-observation factor enters.
    Return one intercept and diagnostic per target, plus updated predictions
    on C_L[:, k-1]. Rows outside that prediction sample remain NaN.
    """
    if not 1 <= k <= L_M.shape[1]:
        raise ValueError('k must be between 1 and the number of L_M columns.')
    if len(models['pi_RL']) != L_M.shape[1]:
        raise ValueError('There must be one fitted pi_RL model per L_M column.')
    selected = C_L[:, k]
    predict_on = C_L[:, k-1]
    if not selected.any():
        raise ValueError(f'No subjects have the first {k} confounders observed.')
    if not np.isfinite(T_k_updated[selected]).all():
        raise ValueError('Updated pseudo-outcomes must be finite on the fitting sample.')

    denominator = np.ones(selected.sum())
    for h in range(k):
        X = np.column_stack((L_O[selected], L_M[selected, :h]))
        denominator *= predict_class_probability(models['pi_RL'][h], X, True)
    if np.any(denominator == 0):
        raise ValueError('Targeting probability product underflowed to zero.')
    with np.errstate(over='ignore'):
        weights = 1 / denominator
    if not np.isfinite(weights).all():
        raise ValueError('Targeting weights must be finite; inverse probabilities overflowed.')

    X_predict = np.column_stack((
        np.ones(predict_on.sum()), L_O[predict_on], L_M[predict_on, :k-1],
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


def TMLEB(Y, A, L_O, L_M, a, estimators=None, link_function_suite=None,
          tolerance=None, return_intermediates=False, residual_tolerance=1e-8,
          return_inference=False, ci_level=0.95):
    """Estimate E(Y^a) for each requested exposure using Algorithm 2.

    Inputs follow TMLEA, but L_M columns define an ordered sequence of q
    partially observed confounders. estimators accepts pi_A, pi_RA, and
    pi_RL; pi_RL is one name or model reused through independent fits for
    all q observation models, or a list of q names/models in L_M column
    order. It defaults to 'logistic', regardless of q.

    Y and L_O must be fully observed and finite. Missing A and L_M entries
    are np.nan. Each target in a must occur among complete cases.

    R_L has shape (n, q), and C_L has shape (n, q+1): column 0 is all
    True and column k means that the first k confounders are observed.
    R selects complete exposure/confounder rows. Step 2 fits one outcome
    model on R, then predicts T_q_initial for each target wherever C_L[:, -1]
    is True, including rows with missing A. Other prediction rows are NaN.
    link_function_suite selects the outcome regression as in TMLEA; its
    estimate_eta_1 override takes precedence over the shared regression.
    estimate_eta_0 optionally overrides the backward regressions: supply one
    name/model/fitting function for every backward stage, or a list of q
    such choices. List entry r estimates T_r, for r = 0, ..., q-1, so the
    list is used in reverse order. Entries may mix names and model objects.
    Omitted overrides use regression. Supplied model objects are copied for
    every fit, including separate fits for each exposure target. Backward
    regressions must support fractional pseudo-outcomes and predict means.
    The default logistic outcome estimator requires binary Y.
    Step 3 targets these predictions using one epsilon per exposure target
    and weights from pi_A, pi_RA, and all q pi_RL models. tolerance controls
    the epsilon solver; residual_tolerance controls its equation check.
    Step 4 uses an explicit backward for loop, alternating regression (A)
    and targeting (B) for k = q, ..., 1. Each A step uses the preceding
    updated predictions; B expands predictions from C_k to C_(k-1).
    Step 5 averages the final T_0 predictions over all subjects. By default,
    return an array of estimates of shape (len(a),), preserving target order.
    With return_intermediates=True, return a dictionary containing estimates,
    a, models, eta_1, T_q_initial, epsilon_q, T_q_updated, eta_backward,
    T_initial, nu_backward, T_updated, T_0_initial, T_0_updated,
    targeting_diagnostics, and a copy of the resolved link_function_suite.
    Set return_inference=True to return a dictionary with estimates, se,
    ci_lower, ci_upper (Wald, at ci_level), ci_level and influence: the
    (n, len(a)) efficient influence function at the targeted fit (see
    influence_functions.py), with se = sd(influence) / sqrt(n). Pass it to
    influence_functions.contrast for differences such as E(Y^1) - E(Y^0).
    With return_intermediates=True these keys are included as well.
    The stage dictionaries use the stage r as the key: T_initial/T_updated
    contain stages 0 through q; eta_backward/nu_backward contain 0 through
    q-1. Each prediction array has shape (n, len(a)). Initial backward
    predictions for stage r are NaN outside C_(r+1); updated predictions
    are NaN outside C_r. T_0_updated contains predictions for everyone.
    targeting_diagnostics has step_3 (one diagnostic per target) and step_4
    (a dictionary keyed by the updated stage r, one diagnostic per target).
    """
    Y = np.asarray(Y, dtype=float)
    A = np.asarray(A, dtype=float)
    L_O = np.asarray(L_O, dtype=float)
    L_M = np.asarray(L_M, dtype=float)
    a = np.asarray(a)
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

    if link_function_suite is None:
        link_function_suite = LOGISTIC_LINK_FUNCTION_SUITE.copy()
    if not isinstance(link_function_suite, dict):
        raise TypeError('link_function_suite must be a dictionary.')
    link_function_suite = link_function_suite.copy()
    link_function_suite.setdefault('estimate_epsilon', estimate_epsilon_brent)
    link_function_suite['estimate_eta_1'] = resolve_regression(link_function_suite, 'estimate_eta_1')
    q = L_M.shape[1]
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
            and not np.isin(Y, [0, 1]).all()):
        raise ValueError('The default logistic outcome estimator requires binary Y.')

    R_A = ~np.isnan(A)
    R_L = ~np.isnan(L_M)
    C_L = np.column_stack((
        np.ones(len(Y), dtype=bool),
        np.logical_and.accumulate(R_L, axis=1),
    ))
    R = R_A & C_L[:, -1]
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
        'pi_RA': fit_pi_RA(R_A, L, C_L[:, -1], estimator_choices['pi_RA']),
        'pi_RL': fit_pi_RL(L_O, L_M, estimator_choices['pi_RL']),
    }

    # Step 2: one complete-case outcome fit, with predictions for each target.
    eta_1 = fit_eta_1(Y, A, L, R, link_function_suite)
    T_q_initial = predict_T_1_initial(eta_1, L, C_L[:, -1], a)

    # Step 3: target the outcome predictions with sequential observation weights.
    epsilon_q, T_q_updated, diagnostics_q = target_T_q(
        Y, A, L, L_O, L_M, R, C_L[:, -1], a, models, T_q_initial,
        link_function_suite, tolerance, residual_tolerance,
    )

    # Step 4: alternate A and B, feeding each updated stage into the next fit.
    eta_backward = {}
    T_initial = {q: T_q_initial}
    T_updated = {q: T_q_updated}
    nu_backward = {}
    diagnostics_backward = {}
    for k in range(q, 0, -1):
        eta_backward[k-1], T_initial[k-1] = fit_T_k_minus_1(
            T_updated[k], L_O, L_M, C_L, k, backward_regressions[k-1],
        )
        nu_backward[k-1], T_updated[k-1], diagnostics_backward[k-1] = target_T_k_minus_1(
            T_updated[k], T_initial[k-1], eta_backward[k-1],
            L_O, L_M, C_L, k, models, link_function_suite,
            tolerance, residual_tolerance,
        )

    # Step 5: empirical average of the final predictions over all subjects.
    estimates = T_updated[0].mean(axis=0)
    if not (return_intermediates or return_inference):
        return estimates

    inference = wald_inference(estimates, influence_tmle_b(
        Y, A, L_O, L_M, a, models, T_updated, estimates,
    ), ci_level)
    if not return_intermediates:
        return dict(inference, a=a.copy())

    return {
        **inference,
        'estimates': estimates,
        'targeting_diagnostics': {'step_3': diagnostics_q, 'step_4': diagnostics_backward},
        'a': a.copy(),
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
