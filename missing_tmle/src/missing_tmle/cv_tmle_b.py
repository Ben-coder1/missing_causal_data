"""Cross-fitted TMLE-B (CV-TMLE version of Algorithm 2)."""

import numpy as np
from .probability_helpers import add_note, resolve_estimators
from .link_function_suites import (
    LOGISTIC_LINK_FUNCTION_SUITE, estimate_logistic_regression, resolve_regression,
    estimate_fluctuation_brent,
)
from .influence_functions import influence_cross_fitted, wald_inference
from .cross_fitting import make_folds, default_strata, cross_fit_missing_data_tmle
# TMLE-A's confounder_observed model fit takes any indicator and predictors, so it is reused
# unchanged for each stage.
from .tmle_a import fit_confounder_observed_models as fit_one_confounder_observed_model


def columns_per_stage(lookback, n_missing_confounders):
    """Turn lookback into the stage layout stage_column_counts used by CVTMLEB.

    Stage k predicts from the first stage_column_counts[k-1] missing_confounders columns, with
    stage_column_counts[k-1] = k - lookback[k-1] for k = 1, ..., n_missing_confounders
    (lookback indexed from 0), and stage_column_counts[n_missing_confounders] =
    n_missing_confounders.

    Keyword arguments:
    lookback -- one integer per missing_confounders column, entry k (1-based) between 1 and k
        and at most 1 more than the previous entry; None means all 1, TMLE-B's
        full sequence.
    n_missing_confounders -- number of missing_confounders columns.

    Returns:
    stage_column_counts -- list of n_missing_confounders+1 nondecreasing column counts, e.g.
        [0, 1, 2, 2, 4] for lookback [1, 1, 1, 2]. stage_column_counts[k-1] is the number of
        missing_confounders columns used by the stage k confounder_observed_model and the stage k-1
        backward regression; stage_column_counts[n_missing_confounders] = n_missing_confounders
        covers the outcome stage, which uses every column. Raises ValueError for an invalid
        lookback.
    """
    if lookback is None:
        return list(range(n_missing_confounders + 1))
    steps = [] if np.ndim(lookback) != 1 else list(lookback)
    if np.ndim(lookback) != 1 or len(steps) != n_missing_confounders or not all(
            isinstance(step, (int, np.integer)) and not isinstance(step, bool) for step in steps):
        raise ValueError(f'lookback must contain one integer per missing_confounders column ({n_missing_confounders}).')
    stage_column_counts = [stage - int(step) for stage,
                           step in enumerate(steps, start=1)] + [n_missing_confounders]
    if any(step < 1 for step in steps) or any(count < 0 for count in stage_column_counts):
        raise ValueError('Entry k of lookback must lie between 1 and k.')
    if any(later < earlier for earlier, later in zip(stage_column_counts, stage_column_counts[1:])):
        raise ValueError('A later stage cannot use fewer missing_confounders columns than an earlier stage: '
                         'lookback may grow by at most 1 from one column to the next.')
    return stage_column_counts


def fit_confounder_observed_models(observed_confounders, missing_confounders,
                                   observed_through_stage,
                                   stage_column_counts, estimator):
    """Fit the n_missing_confounders stage models
    P(C_k = 1 | C_(k-1) = 1, observed_confounders, first stage_column_counts[k-1] columns of
    missing_confounders).

    With stage_column_counts = [0, 1, ..., n_missing_confounders] these are exactly TMLE-B's
    confounder_observed model fits. CVTMLEB calls this once per training set.

    Keyword arguments:
    observed_confounders -- (n_train, n_observed_confounders) fully observed confounders.
    missing_confounders -- (n_train, n_missing_confounders) partially missing confounders in stage
        order.
    observed_through_stage -- (n_train, n_missing_confounders+1) boolean cumulative observation
        masks.
    stage_column_counts -- list of n_missing_confounders+1 column counts from columns_per_stage.
    estimator -- one choice or a list of n_missing_confounders choices, as in TMLE-B.

    Returns:
    models -- list of n_missing_confounders fitted models; entry k-1 is stage k, fitted on rows
        with observed_through_stage[:, k-1] and predicting observed_through_stage[:, k] from
        [observed_confounders, missing_confounders[:, :stage_column_counts[k-1]]]. It is
        AlwaysObserved when observed_through_stage[:, k] is True on every row with
        observed_through_stage[:, k-1]; an empty observed_through_stage[:, k-1] raises ValueError.
    """
    n_missing_confounders = missing_confounders.shape[1]
    choices = estimator if isinstance(estimator, list) else [estimator] * n_missing_confounders
    if len(choices) != n_missing_confounders:
        raise ValueError(f'estimator must contain one choice per missing_confounders column ({n_missing_confounders}); got {len(choices)}.')
    models = []
    for stage in range(1, n_missing_confounders + 1):
        rows = observed_through_stage[:, stage - 1]
        if not rows.any():
            raise ValueError(f'No subjects have all confounders preceding stage {stage} observed.')
        try:
            models.append(fit_one_confounder_observed_model(
                observed_through_stage[rows, stage],
                np.column_stack((observed_confounders[rows],
                                 missing_confounders[rows, :stage_column_counts[stage - 1]])),
                choices[stage - 1]))
        except Exception as error:
            add_note(error, f'This confounder_observed_model is stage {stage}.')
            raise
    return models


def CVTMLEB(outcome, exposure, observed_confounders, missing_confounders, target_exposures, folds=5,
            random_state=None, estimators=None,
            link_function_suite=None, tolerance=None, return_intermediates=False,
            residual_tolerance=1e-8, return_inference=False, ci_level=0.95,
            lookback=None, groups=None, probability_bound=None):
    """Estimate E(Y^a) for each requested exposure with cross-fitted TMLE-B.

    Inputs and options follow TMLEB, including a list-valued confounder_observed estimator and
    a list-valued estimate_backward_model. Each nuisance
    (the exposure and exposure_observed models, the n_missing_confounders confounder_observed
    models, the outcome model and each backward regression) is fitted once per training set, n_folds
    times in all (observation models may be AlwaysObserved in a fold), and enters targeting and
    inference through held-out predictions; training-row predictions only build the next stage's
    pseudo-outcomes. Backward stage k-1 for fold v is fitted on fold v's training rows in C_k
    (train & observed_through_stage[:, k]), to fold v's own targeted stage-k predictions. Step 3 and
    each backward targeting step solve one pooled fluctuation per target over the eligible
    rows of all folds; the estimate is the mean of the held-out T_0
    predictions. The influence function and SE use each row's fold-specific
    nuisances (influence_functions.influence_cross_fitted). With n_missing_confounders = 1 this is
    the same algorithm as CVTMLEA.

    Keyword arguments:
    outcome -- (n,) outcome, fully observed and finite.
    exposure -- (n,) exposure, np.nan where missing.
    observed_confounders -- (n, n_observed_confounders) fully observed confounders; one confounder
        may be (n,).
    missing_confounders -- (n, n_missing_confounders) partially missing confounders, np.nan where
        missing; the column order is the stage order. One confounder may be (n,).
    target_exposures -- (n_targets,) distinct target exposure values, or a single value. Results
        follow this order.
    folds -- the number of folds n_folds; an array of n fold labels; or a
        scikit-learn splitter, whose test sets must cover every row exactly once
        with each training set the rest of the rows. With an integer, folds are
        stratified on observed exposure and on the cumulative observation pattern, using
        random_state. A splitter such as StratifiedKFold(5, shuffle=True,
        random_state=0) stratifies on the same strata; GroupKFold(5) with
        groups keeps clusters together, though the standard errors still treat
        rows as independent. Every training set needs complete cases with each
        target in target_exposures (default 5).
    random_state -- seed or numpy Generator for the stratified fold assignment,
        used only when folds is an integer (default None).
    estimators -- as in TMLEB; each fold fits its own copies (default None).
    link_function_suite -- as in TMLEB (default None).
    tolerance -- as in TMLEB (default None).
    return_intermediates -- as in TMLEB (default False).
    residual_tolerance -- as in TMLEB (default 1e-8).
    return_inference -- as in TMLEB (default False).
    ci_level -- as in TMLEB (default 0.95).
    lookback -- one integer per missing_confounders column; None means all 1, TMLE-B's full
        sequence. Entry lookback[k-1] sets the stage k confounder_observed_model and the
        stage k-1 backward regression to use the first k - lookback[k-1] missing_confounders
        columns: 1 uses columns 1, ..., k-1, 2 stops one column earlier, and so
        on. For example, [1, 1, 1, 2] gives 0, 1, 2, 2 columns: columns 3 and 4
        behave as one batch given columns 1 and 2. [1, 2, ..., n_missing_confounders] treats all
        columns as one batch. Entry k (1-based) must be in 1, ..., k and may
        exceed the previous entry by at most 1. Each stage still has its own
        confounder_observed_model and targeting step. The reduced models need
        P(C_k = 1 | C_(k-1) = 1, all confounders) to depend only on observed_confounders and the
        columns kept; otherwise the estimate can be biased. TMLE-B's other
        assumptions still apply (default None).
    groups -- (n,) cluster labels passed to a splitter's split, as GroupKFold
        needs; allowed only when folds is a splitter (default None).
    probability_bound -- as in TMLEA (default None).

    Returns:
    estimates -- by default, a (n_targets,) array in the order of target_exposures, the mean of the
        held-out targeted baseline predictions.
    With return_inference=True, a dictionary with estimates, se, ci_lower,
        ci_upper, ci_level, influence and target_exposures, as in TMLEB.
    With return_intermediates=True, a dictionary with TMLEB's keys plus
        folds: the (n,) fold labels;
        columns_per_stage: list of n_missing_confounders counts; entry k-1 is the number of
            missing_confounders columns used by the stage k confounder_observed_model and the stage
            k-1 backward regression (stage_column_counts[:-1]).
        The values that differ from TMLEB are
        models: list of n_folds per-fold dictionaries of fitted probability models;
        outcome_model: list of n_folds per-fold outcome models;
        backward_models: dictionary from stage r = 0, ..., n_missing_confounders-1 to a list of
            n_folds lists, each with one model per target;
        initial_stage_predictions, targeted_stage_predictions: dictionaries from stage r = 0, ...,
            n_missing_confounders to
            (n, n_targets) held-out predictions, both filled on C_r and NaN elsewhere (unlike
            TMLEB's initial predictions), so both stage 0 arrays are filled for
            every subject;
        outcome_fluctuation and backward_fluctuations (stages r = 0, ...,
            n_missing_confounders-1): pooled fluctuations.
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

    if link_function_suite is None:
        link_function_suite = LOGISTIC_LINK_FUNCTION_SUITE.copy()
    if not isinstance(link_function_suite, dict):
        raise TypeError('link_function_suite must be a dictionary.')
    link_function_suite = link_function_suite.copy()
    link_function_suite.setdefault('estimate_fluctuation', estimate_fluctuation_brent)
    link_function_suite['estimate_outcome_model'] = resolve_regression(link_function_suite,
                                                                       'estimate_outcome_model')
    n_missing_confounders = missing_confounders.shape[1]
    backward_choices = link_function_suite.get('estimate_backward_model',
                                               link_function_suite.get('regression'))
    if isinstance(backward_choices, list):
        if len(backward_choices) != n_missing_confounders:
            raise ValueError(f'estimate_backward_model must contain one choice per backward stage ({n_missing_confounders}).')
    else:
        backward_choices = [backward_choices] * n_missing_confounders
    backward_regressions = [
        resolve_regression({'estimate_backward_model': choice}, 'estimate_backward_model')
        for choice in backward_choices
    ]
    link_function_suite['estimate_backward_model'] = backward_regressions
    for name in ('link', 'inverse_link', 'estimate_fluctuation'):
        if not callable(link_function_suite.get(name)):
            raise ValueError(f'link_function_suite must provide callable {name!r}.')
    if (link_function_suite['estimate_outcome_model'] is estimate_logistic_regression
            and not np.isin(outcome, [0, 1]).all()):
        raise ValueError('The default logistic outcome estimator requires binary outcome.')

    observed_through_stage = np.column_stack((
        np.ones(len(outcome), dtype=bool),
        np.logical_and.accumulate(~np.isnan(missing_confounders), axis=1),
    ))
    if not np.isin(target_exposures,
                   exposure[~np.isnan(exposure) & observed_through_stage[:, -1]]).all():
        raise ValueError('Each requested target must occur among complete cases.')

    stage_column_counts = columns_per_stage(lookback, n_missing_confounders)

    labels = make_folds(len(outcome), folds, default_strata(exposure, observed_through_stage),
                        random_state, groups)
    fit = cross_fit_missing_data_tmle(
        outcome, exposure, observed_confounders, missing_confounders, target_exposures,
        observed_through_stage, stage_column_counts, labels,
        lambda train: fit_confounder_observed_models(observed_confounders[train],
                                                     missing_confounders[train],
                                                     observed_through_stage[train],
                                                     stage_column_counts,
                                                     estimator_choices['confounder_observed']),
        estimator_choices, link_function_suite, backward_regressions,
        tolerance, residual_tolerance,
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
    backward = range(n_missing_confounders)
    return {
        **inference,
        'estimates': estimates,
        'targeting_diagnostics': {
            'step_3': fit['diagnostics'][n_missing_confounders],
            'step_4': {stage: fit['diagnostics'][stage] for stage in backward},
        },
        'target_exposures': target_exposures.copy(),
        'folds': labels,
        'columns_per_stage': stage_column_counts[:-1],
        'models': [{key: f[key] for key in ('exposure', 'exposure_observed',
                                            'confounder_observed')} for f in fold_models],
        'outcome_model': [f['outcome_model'] for f in fold_models],
        'initial_outcome_predictions': fit['initial_stage_predictions'][n_missing_confounders],
        'outcome_fluctuation': fit['fluctuations'][n_missing_confounders],
        'targeted_outcome_predictions': fit['targeted_stage_predictions'][n_missing_confounders],
        'backward_models': {stage: [f['backward_models'][stage] for f in fold_models] for stage in backward},
        'initial_stage_predictions': fit['initial_stage_predictions'],
        'backward_fluctuations': {stage: fit['fluctuations'][stage] for stage in backward},
        'targeted_stage_predictions': fit['targeted_stage_predictions'],
        'initial_baseline_predictions': fit['initial_stage_predictions'][0],
        'targeted_baseline_predictions': fit['targeted_stage_predictions'][0],
        'link_function_suite': link_function_suite.copy(),
    }
