"""Cross-fitted TMLE-A (CV-TMLE version of Algorithm 1)."""

import numpy as np
from .probability_helpers import resolve_estimators
from .link_function_suites import (
    LOGISTIC_LINK_FUNCTION_SUITE, estimate_fluctuation_brent,
    estimate_logistic_regression, resolve_regression,
)
from .influence_functions import influence_cross_fitted, wald_inference
from .cross_fitting import make_folds, default_strata, cross_fit_missing_data_tmle
from .tmle_a import fit_confounder_observed_models


def CVTMLEA(outcome, exposure, observed_confounders, missing_confounders, target_exposures, folds=5,
            random_state=None, estimators=None,
            link_function_suite=None, tolerance=None, return_intermediates=False,
            residual_tolerance=1e-8, return_inference=False, ci_level=0.95,
            groups=None, probability_bound=None):
    """Estimate E(Y^a) for each requested exposure with cross-fitted TMLE-A.

    Inputs and options follow TMLEA. Each nuisance
    (the exposure, exposure_observed and confounder_observed models, the outcome model and one
    baseline model per target) is fitted once per training set, n_folds times in all
    (the exposure_observed and confounder_observed models may be AlwaysObserved in a fold), and
    enters targeting and inference through held-out predictions. The baseline models for fold v are
    fitted to fold v's own targeted outcome predictions on its training rows. Steps 3 and 5
    each solve one pooled fluctuation per target over the eligible rows of all
    folds, and the estimate is the mean of the held-out targeted baseline predictions. The
    influence function and SE use each row's fold-specific nuisances
    (influence_functions.influence_cross_fitted).

    Keyword arguments:
    outcome -- (n,) outcome, fully observed and finite.
    exposure -- (n,) exposure, np.nan where missing.
    observed_confounders -- (n, n_observed_confounders) fully observed confounders; one confounder
        may be (n,).
    missing_confounders -- (n, n_missing_confounders) partially missing confounders, np.nan where
        missing; one confounder may be (n,).
    target_exposures -- (n_targets,) distinct target exposure values, or a single value. Results
        follow this order.
    folds -- the number of folds n_folds; an array of n fold labels; or a
        scikit-learn splitter, whose test sets must cover every row exactly once
        with each training set the rest of the rows. With an integer, folds are
        stratified on observed exposure and on the observation pattern
        (exposure_observed, all_confounders_observed), using random_state. A splitter such as
        StratifiedKFold(5, shuffle=True, random_state=0) stratifies on the same strata;
        GroupKFold(5) with groups keeps clusters together, though the standard errors still treat
        rows as independent. Every training set needs complete cases with each
        target in target_exposures (default 5).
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
    probability_bound -- as in TMLEA (default None).

    Returns:
    estimates -- by default, a (n_targets,) array in the order of target_exposures, the mean of the
        held-out targeted baseline predictions.
    With return_inference=True, a dictionary with estimates, se, ci_lower,
        ci_upper, ci_level, influence and target_exposures, as in TMLEA.
    With return_intermediates=True, a dictionary with TMLEA's keys plus folds,
        the (n,) fold labels. The values that differ from TMLEA are
        models: list of n_folds per-fold dictionaries of fitted probability models;
        outcome_model: list of n_folds per-fold outcome models;
        baseline_models: list of n_folds lists, each with one model per target;
        initial_outcome_predictions, targeted_outcome_predictions: (n, n_targets) held-out
            predictions, filled on all_confounders_observed and NaN elsewhere;
        initial_baseline_predictions, targeted_baseline_predictions: (n, n_targets) held-out
            predictions, filled for every subject;
        outcome_fluctuation, baseline_fluctuation: (n_targets,) pooled fluctuations.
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
    link_function_suite.setdefault('estimate_fluctuation', estimate_fluctuation_brent)
    for name in ('estimate_outcome_model', 'estimate_backward_model'):
        link_function_suite[name] = resolve_regression(link_function_suite, name)
    for name in ('link', 'inverse_link', 'estimate_fluctuation'):
        if not callable(link_function_suite.get(name)):
            raise ValueError(f'link_function_suite must provide callable {name!r}.')
    if (link_function_suite['estimate_outcome_model'] is estimate_logistic_regression
            and not np.isin(outcome, [0, 1]).all()):
        raise ValueError('The default logistic outcome estimator requires binary outcome.')

    if observed_confounders.ndim == 1:
        observed_confounders = observed_confounders[:, None]
    if missing_confounders.ndim == 1:
        missing_confounders = missing_confounders[:, None]

    if outcome.ndim != 1 or exposure.shape != outcome.shape or len(outcome) == 0:
        raise ValueError('outcome and exposure must be nonempty 1D arrays of equal length.')
    if (
        observed_confounders.ndim != 2
        or missing_confounders.ndim != 2
        or len(observed_confounders) != len(outcome)
        or len(missing_confounders) != len(outcome)
    ):
        raise ValueError('observed_confounders and missing_confounders must have one row per subject.')
    if not np.isfinite(outcome).all() or not np.isfinite(observed_confounders).all():
        raise ValueError('outcome and observed_confounders must be fully observed and finite.')
    if np.isinf(exposure).any() or np.isinf(missing_confounders).any():
        raise ValueError('Use np.nan for missing values, not infinity.')
    if (
        target_exposures.ndim != 1
        or target_exposures.size == 0
        or np.unique(target_exposures).size != target_exposures.size
    ):
        raise ValueError('a must be a nonempty 1D array of distinct targets.')

    all_confounders_observed = ~np.isnan(missing_confounders).any(axis=1)
    observed_through_stage = np.column_stack((np.ones(len(outcome), dtype=bool),
                                              all_confounders_observed))
    if not np.isin(target_exposures,
                   exposure[~np.isnan(exposure) & all_confounders_observed]).all():
        raise ValueError('Each requested target must occur among complete cases.')


    labels = make_folds(len(outcome), folds, default_strata(exposure, observed_through_stage),
                        random_state, groups)
    fit = cross_fit_missing_data_tmle(
        outcome, exposure, observed_confounders, missing_confounders, target_exposures,
        observed_through_stage, [0, missing_confounders.shape[1]], labels,
        lambda train: [fit_confounder_observed_models(all_confounders_observed[train],
                                                      observed_confounders[train],
                                                      estimator_choices['confounder_observed'])],
        estimator_choices, link_function_suite,
        [link_function_suite['estimate_backward_model']], tolerance, residual_tolerance,
    )

    estimates = fit['estimates']
    if not (return_intermediates or return_inference):
        return estimates

    inference = wald_inference(estimates, influence_cross_fitted(
        outcome, exposure, target_exposures, observed_through_stage,
        fit['targeted_stage_predictions'],
        fit['exposure'],
        fit['exposure_observed'],
        fit['cumulative_confounder_observed_probability'], estimates,
    ), ci_level)
    if not return_intermediates:
        return dict(inference, target_exposures=target_exposures.copy())

    fold_models = fit['fold_models']
    return {
        **inference,
        'estimates': estimates,
        'targeting_diagnostics': {'step_3': fit['diagnostics'][1],
                                  'step_5': fit['diagnostics'][0]},
        'target_exposures': target_exposures.copy(),
        'folds': labels,
        'models': [{key: f[key] for key in ('exposure',
                                            'exposure_observed')} | {'confounder_observed': f['confounder_observed'][0]}
                   for f in fold_models],
        'outcome_model': [f['outcome_model'] for f in fold_models],
        'initial_outcome_predictions': fit['initial_stage_predictions'][1],
        'outcome_fluctuation': fit['fluctuations'][1],
        'targeted_outcome_predictions': fit['targeted_stage_predictions'][1],
        'baseline_models': [f['backward_models'][0] for f in fold_models],
        'initial_baseline_predictions': fit['initial_stage_predictions'][0],
        'baseline_fluctuation': fit['fluctuations'][0],
        'targeted_baseline_predictions': fit['targeted_stage_predictions'][0],
        'link_function_suite': link_function_suite.copy(),
    }
