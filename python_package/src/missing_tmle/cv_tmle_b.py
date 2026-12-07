"""Cross-fitted TMLE-B (CV-TMLE version of Algorithm 2)."""

import numpy as np
from .model_dictionaries import DEFAULT_PI_ESTIMATORS
from .probability_helpers import add_note
from .link_function_suites import (
    LOGISTIC_LINK_FUNCTION_SUITE, estimate_logistic_regression, resolve_regression,
    estimate_epsilon_brent,
)
from .influence_functions import influence_cross_fitted, wald_inference
from .cross_fitting import make_folds, default_strata, cross_fit_missing_data_tmle
# TMLE-A's pi_RL fit takes any indicator and predictors, so it is reused
# unchanged for each stage.
from .tmle_a import fit_pi_RL as fit_one_pi_RL


def columns_per_stage(lookback, q):
    """Turn lookback into m: stage k predicts from the first m[k-1] L_M columns.

    m[k-1] = k - lookback[k-1] for k = 1, ..., q, and m[q] = q.
    """
    if lookback is None:
        return list(range(q + 1))
    steps = [] if np.ndim(lookback) != 1 else list(lookback)
    if np.ndim(lookback) != 1 or len(steps) != q or not all(
            isinstance(step, (int, np.integer)) and not isinstance(step, bool) for step in steps):
        raise ValueError(f'lookback must contain one integer per L_M column ({q}).')
    m = [k - int(step) for k, step in enumerate(steps, start=1)] + [q]
    if any(step < 1 for step in steps) or any(count < 0 for count in m):
        raise ValueError('Entry k of lookback must lie between 1 and k.')
    if any(later < earlier for earlier, later in zip(m, m[1:])):
        raise ValueError('A later stage cannot use fewer L_M columns than an earlier stage: '
                         'lookback may grow by at most 1 from one column to the next.')
    return m


def fit_pi_RL(L_O, L_M, C, m, estimator):
    """Fit the q models P(C_k = 1 | C_(k-1) = 1, L_O, first m[k-1] columns of L_M).

    estimator is one choice or a list of q choices, as in TMLE-B. With
    m = [0, 1, ..., q] these are exactly TMLE-B's pi_RL fits.
    """
    q = L_M.shape[1]
    choices = estimator if isinstance(estimator, list) else [estimator] * q
    if len(choices) != q:
        raise ValueError(f'estimator must contain one choice per L_M column ({q}); got {len(choices)}.')
    models = []
    for k in range(1, q + 1):
        rows = C[:, k - 1]
        if not rows.any():
            raise ValueError(f'No subjects have all confounders preceding stage {k} observed.')
        try:
            models.append(fit_one_pi_RL(
                C[rows, k], np.column_stack((L_O[rows], L_M[rows, :m[k - 1]])), choices[k - 1]))
        except Exception as error:
            add_note(error, f'This pi_RL model is stage {k}.')
            raise
    return models


def CVTMLEB(Y, A, L_O, L_M, a, folds=5, random_state=None, estimators=None,
            link_function_suite=None, tolerance=None, return_intermediates=False,
            residual_tolerance=1e-8, return_inference=False, ci_level=0.95,
            lookback=None, groups=None):
    """Estimate E(Y^a) for each requested exposure with cross-fitted TMLE-B.

    Inputs, estimators (including a list-valued pi_RL), link_function_suite
    (including a list-valued estimate_eta_0), tolerances and the return
    options follow TMLEB; see its docstring. The differences are:

    folds: the number of folds K (default 5), an array of n fold labels, or
        a scikit-learn splitter. With an integer, folds are stratified on
        observed A and on the cumulative observation pattern, using random_state.
        A scikit-learn splitter also works, e.g. StratifiedKFold(5,
        shuffle=True, random_state=0), which stratifies on the same strata,
        or GroupKFold(5) with groups (one cluster label per row) to keep
        clusters together. The standard errors still treat rows as independent.
    groups: cluster labels passed to a splitter's split, as GroupKFold needs.
    lookback: one integer per L_M column (default all 1, TMLE-B's sequence).
        Stage k normally predicts from columns 1, ..., k-1; lookback[k] = 2
        stops one column earlier, at k-2, and so on. It applies to both the
        pi_RL model and the backward regression of that stage. For example,
        [1, 1, 1, 2] gives 0, 1, 2, 2 columns: columns 3 and 4 behave as one
        batch given columns 1 and 2. [1, 2, ..., q] treats all columns as one
        batch. Entry k must be in 1, ..., k and may exceed the previous entry
        by at most 1. Each stage still has its own pi_RL model and targeting
        step. The reduced models need P(C_k = 1 | C_(k-1) = 1, all confounders)
        to depend only on L_O and the columns kept; otherwise the estimate can
        be biased. TMLE-B's other assumptions still apply.
    Every nuisance (pi_A, pi_RA, the q pi_RLk, eta_1 and each backward
    regression) is fitted K times, once per training set, and enters
    targeting and inference through held-out predictions (training-row
    predictions only build the next stage's pseudo-outcomes). Backward stage k-1 for fold v is fitted to fold
    v's own targeted stage-k predictions on its training rows. Step 3 and
    each backward targeting step solve one pooled fluctuation per target
    over the eligible rows of all folds; the estimate is the mean of held-out T_0.
    With q = 1 this is the same algorithm as CVTMLEA.

    With return_intermediates=True, columns_per_stage lists how many L_M
    columns each stage predicts from, models and eta_1 are lists of K per-fold
    fits, eta_backward[r] is a list of K lists (one model per target), and
    folds holds the fold labels. Prediction arrays are held-out predictions;
    T_initial[r] and T_updated[r] are filled on C_r.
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

    C = np.column_stack((
        np.ones(len(Y), dtype=bool),
        np.logical_and.accumulate(~np.isnan(L_M), axis=1),
    ))
    if not np.isin(a, A[~np.isnan(A) & C[:, -1]]).all():
        raise ValueError('Each requested target must occur among complete cases.')

    m = columns_per_stage(lookback, q)
    estimator_choices = DEFAULT_PI_ESTIMATORS.copy()
    if estimators is not None:
        if not isinstance(estimators, dict):
            raise TypeError('estimators must be a dictionary.')
        if estimators.keys() - estimator_choices.keys():
            raise ValueError('Estimator keys must be pi_A, pi_RA, or pi_RL.')
        estimator_choices.update(estimators)

    labels = make_folds(len(Y), folds, default_strata(A, C), random_state, groups)
    fit = cross_fit_missing_data_tmle(
        Y, A, L_O, L_M, a, C, m, labels,
        lambda train: fit_pi_RL(L_O[train], L_M[train], C[train], m, estimator_choices['pi_RL']),
        estimator_choices, link_function_suite, backward_regressions,
        tolerance, residual_tolerance,
    )

    estimates = fit['estimates']
    if not (return_intermediates or return_inference):
        return estimates

    inference = wald_inference(estimates, influence_cross_fitted(
        Y, A, a, C, fit['T_updated'], fit['pi_A'], fit['pi_RA'],
        fit['pi_RL_cumulative'], estimates,
    ), ci_level)
    if not return_intermediates:
        return dict(inference, a=a.copy())

    fold_models = fit['fold_models']
    backward = range(q)
    return {
        **inference,
        'estimates': estimates,
        'targeting_diagnostics': {
            'step_3': fit['diagnostics'][q],
            'step_4': {r: fit['diagnostics'][r] for r in backward},
        },
        'a': a.copy(),
        'folds': labels,
        'columns_per_stage': m[:-1],
        'models': [{key: f[key] for key in ('pi_A', 'pi_RA', 'pi_RL')} for f in fold_models],
        'eta_1': [f['eta_1'] for f in fold_models],
        'T_q_initial': fit['T_initial'][q],
        'epsilon_q': fit['fluctuations'][q],
        'T_q_updated': fit['T_updated'][q],
        'eta_backward': {r: [f['eta_backward'][r] for f in fold_models] for r in backward},
        'T_initial': fit['T_initial'],
        'nu_backward': {r: fit['fluctuations'][r] for r in backward},
        'T_updated': fit['T_updated'],
        'T_0_initial': fit['T_initial'][0],
        'T_0_updated': fit['T_updated'][0],
        'link_function_suite': link_function_suite.copy(),
    }
