"""Cross-fitted TMLE-A (CV-TMLE version of Algorithm 1)."""

import numpy as np
from .model_dictionaries import DEFAULT_PI_ESTIMATORS
from .link_function_suites import (
    LOGISTIC_LINK_FUNCTION_SUITE, estimate_epsilon_brent,
    estimate_logistic_regression, resolve_regression,
)
from .influence_functions import influence_cross_fitted, wald_inference
from .cross_fitting import make_folds, default_strata, cross_fit_missing_data_tmle
from .tmle_a import fit_pi_RL


def CVTMLEA(Y, A, L_O, L_M, a, folds=5, random_state=None, estimators=None,
            link_function_suite=None, tolerance=None, return_intermediates=False,
            residual_tolerance=1e-8, return_inference=False, ci_level=0.95,
            groups=None):
    """Estimate E(Y^a) for each requested exposure with cross-fitted TMLE-A.

    Inputs and options follow TMLEA. Each nuisance (pi_A, pi_RA, pi_RL, eta_1
    and one eta_0 per target) is fitted once per training set, K times in all
    (pi_RA and pi_RL may be AlwaysObserved in a fold), and enters targeting and
    inference through held-out predictions. eta_0 for fold v is fitted to fold
    v's own targeted outcome predictions on its training rows. Steps 3 and 5
    each solve one pooled epsilon per target over the eligible rows of all
    folds, and the estimate is the mean of the held-out T_0 predictions. The
    influence function and SE use each row's fold-specific nuisances
    (influence_functions.influence_cross_fitted).

    Keyword arguments:
    Y -- (n,) outcome, fully observed and finite.
    A -- (n,) exposure, np.nan where missing.
    L_O -- (n, p) fully observed confounders; one confounder may be (n,).
    L_M -- (n, q) partially missing confounders, np.nan where missing; one
        confounder may be (n,).
    a -- (J,) distinct target exposure values. Results follow this order.
    folds -- the number of folds K; an array of n fold labels; or a
        scikit-learn splitter, whose test sets must cover every row exactly once
        with each training set the rest of the rows. With an integer, folds are
        stratified on observed A and on the observation pattern (R_A, R_L), using
        random_state. A splitter such as StratifiedKFold(5, shuffle=True,
        random_state=0) stratifies on the same strata; GroupKFold(5) with
        groups keeps clusters together, though the standard errors still treat
        rows as independent. Every training set needs complete cases with each
        target in a (default 5).
    random_state -- seed or numpy Generator for the stratified fold assignment,
        used only when folds is an integer (default None).
    estimators -- as in TMLEA; each fold fits its own copies (default None).
    link_function_suite -- as in TMLEA (default None).
    tolerance -- as in TMLEA (default None).
    return_intermediates -- as in TMLEA (default False).
    residual_tolerance -- as in TMLEA (default 1e-8).
    return_inference -- as in TMLEA (default False).
    ci_level -- as in TMLEA (default 0.95).
    groups -- (n,) cluster labels passed to a splitter's split, as GroupKFold
        needs; allowed only when folds is a splitter (default None).

    Returns:
    estimates -- by default, a (J,) array in the order of a, the mean of the
        held-out targeted T_0 predictions.
    With return_inference=True, a dictionary with estimates, se, ci_lower,
        ci_upper, ci_level, influence and a, as in TMLEA.
    With return_intermediates=True, a dictionary with TMLEA's keys plus folds,
        the (n,) fold labels. The values that differ from TMLEA are
        models: list of K per-fold dictionaries of fitted pi models;
        eta_1: list of K per-fold outcome models;
        eta_0: list of K lists, each with one model per target;
        T_1_initial, T_1_updated: (n, J) held-out predictions, filled on R_L
            and NaN elsewhere;
        T_0_initial, T_0_updated: (n, J) held-out predictions, filled for every
            subject;
        epsilon_1, epsilon_0: (J,) pooled fluctuations.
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
    if (link_function_suite['estimate_eta_1'] is estimate_logistic_regression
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

    R_L = ~np.isnan(L_M).any(axis=1)
    C = np.column_stack((np.ones(len(Y), dtype=bool), R_L))
    if not np.isin(a, A[~np.isnan(A) & R_L]).all():
        raise ValueError('Each requested target must occur among complete cases.')

    estimator_choices = DEFAULT_PI_ESTIMATORS.copy()
    if estimators is not None:
        if not isinstance(estimators, dict):
            raise TypeError('estimators must be a dictionary.')
        if estimators.keys() - estimator_choices.keys():
            raise ValueError('Estimator keys must be pi_A, pi_RA, or pi_RL.')
        estimator_choices.update(estimators)

    labels = make_folds(len(Y), folds, default_strata(A, C), random_state, groups)
    fit = cross_fit_missing_data_tmle(
        Y, A, L_O, L_M, a, C, [0, L_M.shape[1]], labels,
        lambda train: [fit_pi_RL(R_L[train], L_O[train], estimator_choices['pi_RL'])],
        estimator_choices, link_function_suite,
        [link_function_suite['estimate_eta_0']], tolerance, residual_tolerance,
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
    return {
        **inference,
        'estimates': estimates,
        'targeting_diagnostics': {'step_3': fit['diagnostics'][1],
                                  'step_5': fit['diagnostics'][0]},
        'a': a.copy(),
        'folds': labels,
        'models': [{key: f[key] for key in ('pi_A', 'pi_RA')} | {'pi_RL': f['pi_RL'][0]}
                   for f in fold_models],
        'eta_1': [f['eta_1'] for f in fold_models],
        'T_1_initial': fit['T_initial'][1],
        'epsilon_1': fit['fluctuations'][1],
        'T_1_updated': fit['T_updated'][1],
        'eta_0': [f['eta_backward'][0] for f in fold_models],
        'T_0_initial': fit['T_initial'][0],
        'epsilon_0': fit['fluctuations'][0],
        'T_0_updated': fit['T_updated'][0],
        'link_function_suite': link_function_suite.copy(),
    }
