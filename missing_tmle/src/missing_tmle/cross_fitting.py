"""Fold assignment and the shared cross-fitting engine for CV-TMLE-A/B.

CV-TMLE-A and CV-TMLE-B are implemented similarly to the CV-TMLE of Zheng
and van der Laan (2011), but for TMLE-A and TMLE-B: every nuisance function
is fitted on the training folds and used for targeting and inference only
through its held-out predictions.
Each targeting step solves ONE pooled fluctuation per target
over its eligible rows, pooled across folds, as in the pooled form of
CV-TMLE (Levy, arXiv 1811.04573).

TMLE-A and TMLE-B share one structure, so one engine runs both. The
confounder-observation process has n_stages stages with cumulative masks
observed_through_stage[:, 0] (everyone), ..., observed_through_stage[:, n_stages]
(all confounders observed). Stage k uses the first stage_column_counts[k] columns of
missing_confounders:
    TMLE-A: n_stages = 1, stage_column_counts = [0, n_missing_confounders]
            (one joint all_confounders_observed stage given observed_confounders)
    TMLE-B: n_stages = n_missing_confounders,
            stage_column_counts = [0, 1, ..., n_missing_confounders]; with lookback,
            entries may be smaller, e.g. [0, 1, 2, 2, 4] when stage 4 looks back 2 columns
The observation model for stage k predicts observed_through_stage[:, k] among
observed_through_stage[:, k-1] from
[observed_confounders, missing_confounders[:, :stage_column_counts[k-1]]], and the backward
regression for stage k-1 regresses the stage-k pseudo-outcome on
[1, observed_confounders, missing_confounders[:, :stage_column_counts[k-1]]].

Backward regressions are cross-fitted by giving each fold its own training
chain: fold v's pseudo-outcome on its training rows is built from fold v's
own models plus the pooled fluctuation scalars. Fold v's data therefore
enter fold v's nuisances only through those finite-dimensional scalars.
"""

import numpy as np

from .probability_helpers import (
    add_note,
    fit_exposure_model,
    fit_exposure_observed_model,
    predict_class_probability,
)
from .outcome_helpers import fit_outcome_model, predict_initial_outcome
from .link_function_suites import check_fluctuation_solution, warn_inverse_link_boundaries


def make_folds(n, folds=5, strata=None, random_state=None, groups=None):
    """Assign every row to one cross-fitting fold.

    With an integer number of folds, rows are shuffled within each stratum and
    dealt round-robin, so every fold gets a near-equal share of each stratum.
    A scikit-learn splitter's split(X, y, groups) receives the stratum codes as
    y (so StratifiedKFold stratifies on them) and groups; its test sets must
    cover every row exactly once, with each training set the rest of the rows.

    Keyword arguments:
    n -- number of rows to assign.
    folds -- the number of folds n_folds, an integer from 2 to n; an (n,) array of
        sortable fold labels with at least 2 distinct values, relabelled to
        0, ..., n_folds-1 in sorted order; or a scikit-learn splitter (an object with
        split, such as KFold, StratifiedKFold or GroupKFold) (default 5).
    strata -- (n,) or (n, d) array; rows with the same value (the same whole row
        when d > 1) form one stratum. None puts every row in one stratum. Ignored
        when folds is an array of labels (default None).
    random_state -- seed or numpy Generator for the shuffle within strata. Used
        only when folds is an integer; set a splitter's own random_state instead
        (default None).
    groups -- (n,) cluster labels passed to the splitter's split, as GroupKFold
        needs. Allowed only with a splitter (default None).

    Returns:
    labels -- (n,) integer array of fold labels 0, ..., n_folds-1. Row i is held out
        in fold labels[i] and is a training row for every other fold.
    """
    if hasattr(folds, 'split'):
        return _labels_from_splitter(folds, n, strata, groups)
    if groups is not None:
        raise ValueError('groups is used only with a scikit-learn splitter such as GroupKFold.')
    if np.ndim(folds) == 0:
        n_folds = int(folds)
        if n_folds != folds or n_folds < 2:
            raise ValueError('folds must be an integer of at least 2 or an array of labels.')
        if n_folds > n:
            raise ValueError('folds cannot exceed the number of rows.')
        rng = np.random.default_rng(random_state)
        if strata is None:
            groups = np.zeros(n, dtype=int)
        else:
            strata = np.asarray(strata)
            strata = strata.reshape(n, -1) if strata.ndim > 1 else strata[:, None]
            groups = np.unique(strata, axis=0, return_inverse=True)[1].ravel()
        labels = np.empty(n, dtype=int)
        start = 0
        for group in np.unique(groups):
            rows = rng.permutation(np.flatnonzero(groups == group))
            labels[rows] = (start + np.arange(rows.size)) % n_folds
            start = (start + rows.size) % n_folds
        return labels

    folds = np.asarray(folds)
    if folds.shape != (n,):
        raise ValueError('A fold-label array must have one entry per row.')
    unique, labels = np.unique(folds, return_inverse=True)
    if unique.size < 2:
        raise ValueError('Cross-fitting needs at least 2 folds.')
    return labels.ravel()


def _labels_from_splitter(splitter, n, strata, groups):
    """Turn a scikit-learn splitter's test sets into fold labels.

    Checks that the test sets partition the rows: raises ValueError when a
    row is in more than one test set or in none, when a training set is not
    exactly the rows outside its test set, or when every row gets label 0.

    Keyword arguments:
    splitter -- object with split(X, y, groups), such as KFold, StratifiedKFold
        or GroupKFold.
    n -- number of rows.
    strata -- (n,) or (n, d) array, or None. Its distinct values (whole rows when
        d > 1) are coded 0, 1, ... and passed to split as y; None passes all zeros.
    groups -- (n,) cluster labels passed to split, or None.

    Returns:
    labels -- (n,) integer array; labels[i] = v when row i is in the test set of
        the splitter's v-th split (counting from 0). A split with an empty test
        set leaves its label unused.
    """
    if strata is None:
        codes = np.zeros(n, dtype=int)
    else:
        strata = np.asarray(strata)
        strata = strata.reshape(n, -1) if strata.ndim > 1 else strata[:, None]
        codes = np.unique(strata, axis=0, return_inverse=True)[1].ravel()
    if groups is not None and len(groups) != n:
        raise ValueError('groups must have one entry per row.')
    labels = np.full(n, -1)
    rows = np.arange(n)
    for fold, (train, test) in enumerate(splitter.split(np.zeros((n, 1)), codes, groups)):
        test = rows[test]
        if np.any(labels[test] >= 0):
            raise ValueError('The splitter put a row in more than one test fold.')
        if not np.array_equal(np.sort(rows[train]), np.setdiff1d(rows, test)):
            raise ValueError('Each training set must be every row outside its test fold.')
        labels[test] = fold
    if np.any(labels < 0):
        raise ValueError('The splitter left some rows out of every test fold.')
    if labels.max() < 1:
        raise ValueError('Cross-fitting needs at least 2 folds.')
    return labels


def default_strata(exposure, observed_through_stage):
    """Build the default fold strata from the exposure and the observation pattern.

    Keyword arguments:
    exposure -- (n,) exposure, np.nan where missing. Missing is coded as infinity,
        which callers have already ruled out as an observed value, so rows with
        exposure missing form their own strata.
    observed_through_stage -- (n, n_stages+1) boolean cumulative observation masks (see the module
        docstring); observed_through_stage[:, k] marks rows observed through stage k.

    Returns:
    strata -- (n, n_stages+2) float array
        [exposure code, observed_through_stage[:, 0], ..., observed_through_stage[:, n_stages]], one
        row per subject, to pass to make_folds.
    """
    exposure_code = np.where(np.isnan(exposure), np.inf, exposure)
    return np.column_stack((exposure_code, observed_through_stage))


def _stage_features(observed_confounders, missing_confounders, n_leading_columns, rows):
    """Build a stage's predictors [observed_confounders, missing_confounders[:, :n_leading_columns]]
    on the selected rows.

    Keyword arguments:
    observed_confounders -- (n, n_observed_confounders) fully observed confounders.
    missing_confounders -- (n, n_missing_confounders) partially missing confounders, in stage order.
    n_leading_columns -- number of leading missing_confounders columns to include
        (stage_column_counts[k-1] for stage k).
    rows -- (n,) boolean mask of the rows to keep.

    Returns:
    X -- (rows.sum(), p + n_leading_columns) array
        [observed_confounders, missing_confounders[:, :n_leading_columns]] on the selected rows,
        without an intercept column.
    """
    return np.column_stack((observed_confounders[rows],
                            missing_confounders[rows, :n_leading_columns]))


def _solve(link_function_suite, weighted_outcome_sum, offset, weights, tolerance,
           residual_tolerance):
    """Solve one pooled targeting equation for fluctuation and check the solution.

    Keyword arguments:
    link_function_suite -- resolved link function suite; uses estimate_fluctuation
        and inverse_link.
    weighted_outcome_sum -- scalar weighted-sum target, sum(weights * response) over the fitting
        rows (not a stage index).
    offset -- (n_fit,) initial predictions on the link scale, g(initial), on the
        fitting rows.
    weights -- (n_fit,) positive inverse-probability weights on the fitting rows.
    tolerance -- absolute tolerance on fluctuation, passed to the solver; None
        lets the built-in solvers use 1e-8.
    residual_tolerance -- bound on the weighted-mean equation error, checked
        after the solve.

    Returns:
    fluctuation -- scalar fluctuation, an intercept on the link scale solving
        sum(weights * inverse_link(offset + fluctuation)) = weighted_outcome_sum.
    diagnostic -- dictionary from check_fluctuation_solution: fluctuation_tolerance,
        residual_tolerance, the achieved weighted_mean_error and converged.
    """
    fluctuation = link_function_suite['estimate_fluctuation'](
        weighted_outcome_sum, offset, weights, link_function_suite['inverse_link'],
        tolerance=tolerance,
    )
    diagnostic = check_fluctuation_solution(
        weighted_outcome_sum, offset, weights, fluctuation, link_function_suite['inverse_link'],
        tolerance, residual_tolerance,
    )
    return fluctuation, diagnostic


def _update(link_function_suite, initial, fluctuation, context):
    """Apply a fluctuation to initial predictions: inverse_link(g(initial) + fluctuation).

    Raises ValueError on nonfinite link values or updated predictions, and warns
    when expit predictions round to exactly 0 or 1 or exp predictions underflow
    to 0. No clipping is applied.

    Keyword arguments:
    link_function_suite -- resolved link function suite; uses g and inverse_link.
    initial -- 1D array of initial predictions on the outcome-mean scale.
    fluctuation -- scalar fluctuation from _solve.
    context -- short label for the boundary warning, such as
        'T_2 update for target column 0'.

    Returns:
    updated -- array shaped like initial, holding the targeted predictions on
        the outcome-mean scale.
    """
    offsets = link_function_suite['link'](initial)
    if not np.isfinite(offsets).all():
        raise ValueError('Initial predictions must have finite link values; no clipping is applied.')
    updated = link_function_suite['inverse_link'](offsets + fluctuation)
    if not np.isfinite(updated).all():
        raise ValueError('The inverse link overflowed or produced nonfinite predictions.')
    warn_inverse_link_boundaries(updated, link_function_suite['inverse_link'], context)
    return updated


def _inverse_weights(denominator):
    """Turn probability products into finite targeting weights.

    Keyword arguments:
    denominator -- 1D array of probability products on the fitting rows:
        exposure_probability[rows, j] * exposure_observed_probability[rows] *
        cumulative[rows, n_stages] with rows = complete_case & (exposure == a_j) in step 3, or
        cumulative[observed_through_stage[:, k], k] in step 4(B).

    Returns:
    weights -- 1 / denominator, all finite. Raises ValueError if any product
        is zero or any weight is nonfinite.
    """
    if np.any(denominator == 0):
        raise ValueError('Targeting probability product underflowed to zero.')
    with np.errstate(over='ignore'):
        weights = 1 / denominator
    if not np.isfinite(weights).all():
        raise ValueError('Targeting weights must be finite; inverse probabilities overflowed.')
    return weights


def _shift_chains(chains, labels, observed, stage, target_index, fluctuation, link_function_suite):
    """Add one pooled fluctuation to every fold's training chain, in place.

    Each fold's chain holds that fold's own initial predictions on its own
    training rows. Adding the pooled fluctuation (estimated from the held-out
    rows of all folds) on the link scale targets them, so fold v's next
    backward regression is fitted to targeted pseudo-outcomes from fold v's
    own models and the pooled fluctuations.

    Keyword arguments:
    chains -- list with one dictionary per fold; chains[v][r] is an (n, n_targets)
        array of fold v's stage-r predictions, filled on fold v's training rows
        observed through stage r and NaN elsewhere.
    labels -- (n,) fold labels 0, ..., n_folds-1 from make_folds.
    observed -- (n,) boolean mask observed_through_stage[:, stage] of rows on which stage
        predictions exist.
    stage -- the stage r whose chain entries are updated.
    target_index -- target column, an index into a.
    fluctuation -- scalar pooled fluctuation for this stage and target.
    link_function_suite -- resolved link function suite; uses g and inverse_link.

    Returns:
    None; chains[v][stage][:, j] is updated on fold v's training rows within
        observed, for every fold v.
    """
    for fold, chain in enumerate(chains):
        rows = (labels != fold) & observed
        chain[stage][rows, target_index] = link_function_suite['inverse_link'](
            link_function_suite['link'](chain[stage][rows, target_index]) + fluctuation)


def check_stage_layout(missing_confounders, observed_through_stage, stage_column_counts,
                       backward_regressions):
    """Check that the stage layout stage_column_counts, the masks observed_through_stage and the
    backward regressions agree.

    Raises ValueError if the lengths disagree, if stage_column_counts is not nondecreasing within
    0, ..., n_missing_confounders, or if a row observed through stage k is missing any of the first
    stage_column_counts[k] missing_confounders columns.

    Keyword arguments:
    missing_confounders -- (n, n_missing_confounders) partially missing confounders, np.nan where
        missing.
    observed_through_stage -- (n, n_stages+1) boolean cumulative observation masks;
        observed_through_stage[:, 0] is all True and observed_through_stage[:, k] marks rows
        observed through stage k.
    stage_column_counts -- list of n_stages+1 nondecreasing column counts; stage_column_counts[k-1]
        columns of missing_confounders are the predictors of the stage k confounder_observed_model
        and of the stage k-1 backward regression, and rows in observed_through_stage[:, k] must have
        the first stage_column_counts[k] observed.
    backward_regressions -- list of n_stages resolved fitting functions, one per
        backward stage.

    Returns:
    None.
    """
    n_stages = observed_through_stage.shape[1] - 1
    if len(stage_column_counts) != n_stages + 1 or len(backward_regressions) != n_stages:
        raise ValueError(f'With {n_stages} stages, stage_column_counts needs {n_stages + 1} entries and backward_regressions {n_stages}.')
    nondecreasing = all(earlier <= later for earlier, later
                        in zip(stage_column_counts, stage_column_counts[1:]))
    in_range = (
        0 <= stage_column_counts[0] <= stage_column_counts[-1] <= missing_confounders.shape[1]
    )
    if not nondecreasing or not in_range:
        raise ValueError('stage_column_counts must be nondecreasing and between 0 and the number of missing_confounders columns.')
    if any(
        np.isnan(
            missing_confounders[observed_through_stage[:, stage], : stage_column_counts[stage]]
        ).any()
        for stage in range(n_stages + 1)
    ):
        raise ValueError('stage_column_counts uses missing_confounders columns that are missing for rows observed through that stage.')


def check_training_targets(exposure, target_exposures, complete_case, labels):
    """Check that each fold's training set has complete cases with every target.

    Raises ValueError naming the first fold and target with none, since that
    fold's exposure_model would have no class for the target.

    Keyword arguments:
    exposure -- (n,) exposure, np.nan where missing.
    target_exposures -- (n_targets,) target exposure values.
    complete_case -- (n,) boolean complete-case mask: exposure observed and every confounder
        observed.
    labels -- (n,) fold labels 0, ..., n_folds-1.

    Returns:
    None.
    """
    for fold in range(labels.max() + 1):
        missing_targets = ~np.isin(target_exposures, exposure[(labels != fold) & complete_case])
        if missing_targets.any():
            raise ValueError(
                f'Training set for fold {fold} has no complete cases with exposure '
                f'{target_exposures[missing_targets][0]!r}; use fewer folds or other fold labels.'
            )


def fit_fold_models(outcome, exposure, confounders, complete_case, observed_through_stage, train,
                    fit_confounder_observed_models, probability_estimators, link_function_suite):
    """Steps 1-2 (fit): fit one fold's probability models and outcome model on its training rows.

    Keyword arguments:
    outcome -- (n,) outcome.
    exposure -- (n,) exposure, np.nan where missing.
    confounders -- (n, n_observed_confounders+n_missing_confounders) all confounders
        [observed_confounders, missing_confounders], np.nan where missing.
    complete_case -- (n,) boolean complete-case mask: exposure observed and
        observed_through_stage[:, n_stages].
    observed_through_stage -- (n, n_stages+1) boolean cumulative observation masks.
    train -- (n,) boolean mask of this fold's training rows (labels != v).
    fit_confounder_observed_models -- function fit_confounder_observed_models(train) returning the
        list of n_stages fitted stage observation models for a training mask.
    probability_estimators -- dictionary of estimator choices (names or model objects)
        with keys exposure and exposure_observed; confounder_observed is fitted by
        fit_confounder_observed_models.
    link_function_suite -- resolved link function suite; uses estimate_outcome_model.

    Returns:
    models -- dictionary of this fold's fitted models:
        exposure: P(exposure = a | confounders, complete_case = 1), fitted on training complete
            cases;
        exposure_observed: P(exposure_observed = 1 | confounders, C_s), fitted on training rows in
            C_s, or
            AlwaysObserved when all of them have exposure observed;
        confounder_observed: list of n_stages stage models, entry k-1 predicting
            observed_through_stage[:, k] among observed_through_stage[:, k-1];
        outcome_model: the initial outcome model for
            E(outcome | exposure, confounders, complete_case = 1), fitted on training complete cases
            (train & complete_case);
        backward_models: an empty dictionary that fit_previous_stage fills, keyed by
            stage r, with one backward model per target.
    """
    n_stages = observed_through_stage.shape[1] - 1
    models = {
        'exposure': fit_exposure_model(exposure[train], confounders[train], complete_case[train],
                                       probability_estimators['exposure']),
        'exposure_observed': fit_exposure_observed_model(~np.isnan(exposure[train]),
                                                         confounders[train],
                                                         observed_through_stage[train, n_stages],
                                                         probability_estimators['exposure_observed']),
        'confounder_observed': fit_confounder_observed_models(train),
    }
    if len(models['confounder_observed']) != n_stages:
        raise ValueError(f'fit_confounder_observed_models must return {n_stages} stage models.')
    models['outcome_model'] = fit_outcome_model(outcome[train], exposure[train], confounders[train],
                                                complete_case[train], link_function_suite)
    models['backward_models'] = {}
    return models


def predict_targeting_probabilities(models, exposure, confounders, observed_confounders,
                                    missing_confounders, complete_case, observed_through_stage,
                                    stage_column_counts,
                                    target_exposures, test,
                                    exposure_probability, exposure_observed_probability,
                                    cumulative):
    """Steps 3 and 4(B): fill fold v's held-out targeting probabilities in place.

    The probability models are fitted in step 1 (fit_fold_models); this evaluates fold
    v's models on fold v's rows only, so every row's weight comes from models
    that did not see it. For target a_j, step 3 weights by
    1 / (exposure_probability[:, j] * exposure_observed_probability * cumulative[:, n_stages]); step
    4(B) for stage k-1 weights by 1 / cumulative[:, k].

    Keyword arguments:
    models -- fold v's fitted models from fit_fold_models.
    exposure -- (n,) exposure, np.nan where missing.
    confounders -- (n, n_observed_confounders+n_missing_confounders) all confounders
        [observed_confounders, missing_confounders].
    observed_confounders -- (n, n_observed_confounders) fully observed confounders.
    missing_confounders -- (n, n_missing_confounders) partially missing confounders, in stage order.
    complete_case -- (n,) boolean complete-case mask.
    observed_through_stage -- (n, n_stages+1) boolean cumulative observation masks.
    stage_column_counts -- list of n_stages+1 column counts; the stage k confounder_observed_model
        uses missing_confounders[:, :stage_column_counts[k-1]].
    target_exposures -- (n_targets,) target exposure values.
    test -- (n,) boolean mask of fold v's held-out rows (labels == v).
    exposure_probability -- (n, n_targets) array, written on held-out rows with complete_case = 1
        and exposure =
        a_j: exposure_probability(confounders) = P(exposure = a_j | confounders, complete_case = 1)
            in column j.
            Other
        entries are left as they are (NaN as the caller initialises them).
    exposure_observed_probability -- (n,) array, written on held-out rows with complete_case = 1:
        exposure_observed_probability(confounders) = P(exposure_observed = 1 | confounders, C_s).
    cumulative -- (n, n_stages+1) array initialised to ones. For k = 1, ..., n_stages,
        column k is written with prod_{h <= k} pi_RLh on held-out rows observed
        through stage k-1, and set to NaN on held-out rows that never reach
        stage k-1. Column 0 stays 1.

    Returns:
    None; exposure_probability, exposure_observed_probability and cumulative are filled in place.
    """
    n_stages = observed_through_stage.shape[1] - 1
    rows = test & complete_case
    if rows.any():
        exposure_observed_probability[rows] = predict_class_probability(models['exposure_observed'],
                                                                        confounders[rows], True)
    for target_index, target_exposure in enumerate(target_exposures):
        rows = test & complete_case & (exposure == target_exposure)
        if not rows.any():          # no held-out rows need this target
            continue
        exposure_probability[rows, target_index] = predict_class_probability(models['exposure'],
                                                                             confounders[rows],
                                                                             target_exposure)
    for stage in range(1, n_stages + 1):
        rows = test & observed_through_stage[:, stage - 1]
        if rows.any():
            cumulative[rows, stage] = cumulative[rows, stage - 1] * predict_class_probability(
                models['confounder_observed'][stage - 1],
                _stage_features(observed_confounders, missing_confounders,
                                stage_column_counts[stage - 1], rows), True)
        cumulative[test & ~observed_through_stage[:, stage - 1], stage] = np.nan


def predict_initial_outcome_held_out(models, confounders, observed_through_stage, target_exposures,
                                     test,
                                     initial_outcome_predictions):
    """Step 2 (predict): fill fold v's held-out rows of initial_outcome_predictions, in place.

    Evaluates fold v's outcome_model at exposure = a_j for each target, on every held-out row
    with all confounders observed (C_s), including rows with exposure missing or
    different from a_j, because step 3 updates T_s on all of C_s.

    Keyword arguments:
    models -- fold v's fitted models; uses outcome_model.
    confounders -- (n, n_observed_confounders+n_missing_confounders) all confounders
        [observed_confounders, missing_confounders].
    observed_through_stage -- (n, n_stages+1) boolean cumulative observation masks; only
        observed_through_stage[:, n_stages] is used.
    target_exposures -- (n_targets,) target exposure values.
    test -- (n,) boolean mask of fold v's held-out rows (labels == v).
    initial_outcome_predictions -- (n, n_targets) array; column j is written on held-out rows in C_s
        with fold v's prediction of E(outcome | exposure = a_j, confounders, complete_case = 1).

    Returns:
    None; initial_outcome_predictions is filled in place.
    """
    rows = test & observed_through_stage[:, -1]
    if rows.any():
        initial_outcome_predictions[rows] = predict_initial_outcome(models['outcome_model'],
                                                                    confounders, rows,
                                                                    target_exposures)[rows]


def target_outcome_predictions_cross_fitted(outcome, exposure, complete_case,
                                            observed_through_stage, target_exposures, labels,
                                            exposure_probability, exposure_observed_probability,
                                            cumulative,
                                            initial_outcome_predictions, chains,
                                            link_function_suite, tolerance=None,
                                            residual_tolerance=1e-8):
    """Step 3: one pooled fluctuation per target for the outcome predictions.

    For target a_j the fluctuation is fitted on complete cases with exposure = a_j,
    pooled across folds, with offset g(initial_outcome_predictions) and weight
    1 / (exposure_probability * exposure_observed_probability * prod_h pi_RLh) from held-out
    predictions. It then updates every row observed through the last stage (C_s), including rows
    whose exposure is missing or differs from a_j. Each fold's training chain at stage
    n_stages gets the same fluctuation.

    Keyword arguments:
    outcome -- (n,) outcome.
    exposure -- (n,) exposure, np.nan where missing.
    complete_case -- (n,) boolean complete-case mask.
    observed_through_stage -- (n, n_stages+1) boolean cumulative observation masks.
    target_exposures -- (n_targets,) target exposure values.
    labels -- (n,) fold labels 0, ..., n_folds-1.
    exposure_probability -- (n, n_targets) held-out
        P(exposure = a_j | confounders, complete_case = 1), from predict_targeting_probabilities.
    exposure_observed_probability -- (n,) held-out P(exposure_observed = 1 | confounders, C_s).
    cumulative -- (n, n_stages+1) held-out cumulative products of the stage
        observation probabilities; column n_stages is used.
    initial_outcome_predictions -- (n, n_targets) held-out initial predictions from
        predict_initial_outcome_held_out, filled on C_s.
    chains -- list of per-fold training chains; chains[v][n_stages] is updated in
        place.
    link_function_suite -- resolved link function suite; uses g, inverse_link and
        estimate_fluctuation.
    tolerance -- absolute tolerance on each fluctuation, passed to the solver;
        None lets the built-in solvers use 1e-8 (default None).
    residual_tolerance -- bound on each weighted-mean equation error
        (default 1e-8).

    Returns:
    fluctuations -- (n_targets,) pooled fluctuation for each target, in the order of
        target_exposures.
    targeted_outcome_predictions -- (n, n_targets) targeted predictions, filled on C_s and NaN
        elsewhere.
    diagnostics -- list of n_targets dictionaries from check_fluctuation_solution.
    """
    n_stages = observed_through_stage.shape[1] - 1
    targeted_outcome_predictions = np.full_like(initial_outcome_predictions, np.nan)
    fluctuations = np.empty(len(target_exposures))
    diagnostics = []
    for target_index, target_exposure in enumerate(target_exposures):
        selected = complete_case & (exposure == target_exposure)
        weights = _inverse_weights(
            exposure_probability[selected, target_index]
            * exposure_observed_probability[selected]
            * cumulative[selected, n_stages]
        )
        offset = link_function_suite['link'](initial_outcome_predictions[selected, target_index])
        fluctuations[target_index], diagnostic = _solve(
            link_function_suite, np.sum(weights * outcome[selected]), offset, weights,
            tolerance, residual_tolerance)
        diagnostics.append(diagnostic)
        rows = observed_through_stage[:, n_stages]
        targeted_outcome_predictions[rows, target_index] = _update(
            link_function_suite,
            initial_outcome_predictions[rows, target_index],
            fluctuations[target_index],
            f'T_{n_stages} update for exposure {target_exposure!r}',
        )
        _shift_chains(chains, labels, observed_through_stage[:, n_stages], n_stages, target_index,
                      fluctuations[target_index],
                      link_function_suite)
    return fluctuations, targeted_outcome_predictions, diagnostics


def fit_previous_stage(observed_confounders, missing_confounders, observed_through_stage,
                       stage_column_counts, stage, labels,
                       chains, fold_models, estimate_regression):
    """Step 4(A): fit each fold's stage k-1 backward regressions.

    Fold v regresses its own training chain at stage k (its targeted stage-k
    predictions on its training rows) on
    [1, observed_confounders, missing_confounders[:, :stage_column_counts[k-1]]], over its training
    rows observed through stage k, with one model per target. Each model then predicts on fold v's
    held-out rows observed through stage k-1, which form the returned initial predictions, and on
    fold v's training rows observed through stage k-1, which become chains[v][k-1]. Once
    target_previous_stage adds the pooled fluctuation, chains[v][k-1] is the
    response for the next backward regression, if one remains.

    Keyword arguments:
    observed_confounders -- (n, n_observed_confounders) fully observed confounders.
    missing_confounders -- (n, n_missing_confounders) partially missing confounders, in stage order.
    observed_through_stage -- (n, n_stages+1) boolean cumulative observation masks.
    stage_column_counts -- list of n_stages+1 column counts; this stage uses
        missing_confounders[:, :stage_column_counts[k-1]].
    stage -- the stage whose targeted predictions are regressed, 1, ..., n_stages; the
        fitted models are for stage k-1.
    labels -- (n,) fold labels 0, ..., n_folds-1.
    chains -- list of per-fold training chains; chains[v][k] is read and
        chains[v][k-1] is created.
    fold_models -- list of per-fold model dictionaries;
        fold_models[v]['backward_models'][k-1] is set to fold v's list of n_targets models.
    estimate_regression -- resolved fitting function (X, y) returning a model
        whose predict(X) gives means, used for this stage.

    Returns:
    initial_stage_predictions -- (n, n_targets) held-out initial predictions for stage k-1, filled
        on C_(k-1) and NaN elsewhere.
    """
    previous_stage = stage - 1
    n, n_targets = len(labels), chains[0][stage].shape[1]
    initial_stage_predictions = np.full((n, n_targets), np.nan)
    for fold, chain in enumerate(chains):
        test, train = labels == fold, labels != fold
        fit_rows = train & observed_through_stage[:, stage]
        if not fit_rows.any():
            raise ValueError(f'Training set for fold {fold} has no rows observed through stage {stage}.')
        if not np.isfinite(chain[stage][fit_rows]).all():
            raise ValueError('Training pseudo-outcomes must be finite on the fitting sample.')
        test_rows, train_rows = (
            test & observed_through_stage[:, previous_stage],
            train & observed_through_stage[:, previous_stage],
        )
        X_fit, X_test, X_train = (
            np.column_stack((np.ones(rows.sum()),
                             _stage_features(observed_confounders, missing_confounders,
                                             stage_column_counts[previous_stage],
                                             rows)))
            for rows in (fit_rows, test_rows, train_rows))
        chain[previous_stage] = np.full((n, n_targets), np.nan)
        stage_models = []
        for target_index in range(n_targets):
            try:
                model = estimate_regression(X_fit, chain[stage][fit_rows, target_index])
            except Exception as error:
                add_note(error,
                         f'While fitting the stage {previous_stage} backward regression for target '
                         f'column {target_index} on {fit_rows.sum()} training rows of fold {fold}.')
                raise
            stage_models.append(model)
            if test_rows.any():
                initial_stage_predictions[test_rows, target_index] = model.predict(X_test)
            chain[previous_stage][train_rows, target_index] = model.predict(X_train)
        fold_models[fold]['backward_models'][previous_stage] = stage_models
    return initial_stage_predictions


def target_previous_stage(targeted_current_stage, initial_stage_predictions, observed_through_stage,
                          stage, labels, cumulative,
                          chains,
                          link_function_suite, tolerance=None, residual_tolerance=1e-8):
    """Step 4(B): one pooled fluctuation per target for stage k-1.

    The fluctuation is fitted on rows observed through stage k, with the
    updated targeted_current_stage as the response, offset g(initial_stage_predictions) and weight
    1 / prod_{h <= k} pi_RLh from held-out predictions; no exposure probability
    enters. It then updates every row observed through stage k-1. Each fold's
    training chain at stage k-1 gets the same fluctuation.

    Keyword arguments:
    targeted_current_stage -- (n, n_targets) targeted stage-k predictions, finite on C_k.
    initial_stage_predictions -- (n, n_targets) held-out initial stage k-1 predictions from
        fit_previous_stage, filled on C_(k-1).
    observed_through_stage -- (n, n_stages+1) boolean cumulative observation masks.
    stage -- the stage whose updated predictions are the response, 1, ..., n_stages.
    labels -- (n,) fold labels 0, ..., n_folds-1.
    cumulative -- (n, n_stages+1) held-out cumulative products of the stage
        observation probabilities; column k is used.
    chains -- list of per-fold training chains; chains[v][k-1] is updated in
        place.
    link_function_suite -- resolved link function suite; uses g, inverse_link and
        estimate_fluctuation.
    tolerance -- absolute tolerance on each fluctuation, passed to the solver;
        None lets the built-in solvers use 1e-8 (default None).
    residual_tolerance -- bound on each weighted-mean equation error
        (default 1e-8).

    Returns:
    fluctuations -- (n_targets,) pooled fluctuation for each target column.
    targeted_stage_predictions -- (n, n_targets) targeted stage k-1 predictions, filled on C_(k-1)
        and NaN elsewhere.
    diagnostics -- list of n_targets dictionaries from check_fluctuation_solution.
    """
    previous_stage = stage - 1
    selected = observed_through_stage[:, stage]
    weights = _inverse_weights(cumulative[selected, stage])
    if not np.isfinite(targeted_current_stage[selected]).all():
        raise ValueError('Updated pseudo-outcomes must be finite on the fitting sample.')
    targeted_stage_predictions = np.full_like(initial_stage_predictions, np.nan)
    fluctuations = np.empty(initial_stage_predictions.shape[1])
    diagnostics = []
    for target_index in range(initial_stage_predictions.shape[1]):
        offset = link_function_suite['link'](initial_stage_predictions[selected, target_index])
        if not np.isfinite(offset).all():
            raise ValueError('Initial predictions must have finite link values; no clipping is applied.')
        fluctuations[target_index], diagnostic = _solve(
            link_function_suite, np.sum(weights * targeted_current_stage[selected, target_index]),
            offset, weights, tolerance, residual_tolerance)
        diagnostics.append(diagnostic)
        rows = observed_through_stage[:, previous_stage]
        targeted_stage_predictions[rows, target_index] = _update(
            link_function_suite,
            initial_stage_predictions[rows, target_index],
            fluctuations[target_index],
            f'T_{previous_stage} update for target column {target_index}',
        )
        _shift_chains(chains, labels, observed_through_stage[:, previous_stage], previous_stage,
                      target_index,
                      fluctuations[target_index],
                      link_function_suite)
    return fluctuations, targeted_stage_predictions, diagnostics


def cross_fit_missing_data_tmle(outcome, exposure, observed_confounders, missing_confounders,
                                target_exposures, observed_through_stage, stage_column_counts,
                                labels, fit_confounder_observed_models,
                                probability_estimators,
                                link_function_suite, backward_regressions,
                                tolerance=None, residual_tolerance=1e-8):
    """Run cross-fitted TMLE-A or TMLE-B on validated inputs.

    CVTMLEA and CVTMLEB validate the inputs and call this engine; see the
    module docstring for the stage layout.

    Keyword arguments:
    outcome -- (n,) finite outcome.
    exposure -- (n,) exposure, np.nan where missing.
    observed_confounders -- (n, n_observed_confounders) fully observed confounders.
    missing_confounders -- (n, n_missing_confounders) partially missing confounders, np.nan where
        missing; for TMLE-B their column order is the stage order.
    target_exposures -- (n_targets,) distinct target exposure values.
    observed_through_stage -- (n, n_stages+1) boolean cumulative observation masks:
        observed_through_stage[:, 0] is all True and observed_through_stage[:, k] marks rows
        observed through stage k. TMLE-A has n_stages = 1, with observed_through_stage[:, 1] marking
        rows with every missing_confounders column observed.
    stage_column_counts -- list of n_stages+1 column counts: [0, n_missing_confounders] for TMLE-A,
        [0, 1, ..., n_missing_confounders] (or smaller entries with lookback) for TMLE-B.
    labels -- (n,) fold labels 0, ..., n_folds-1 from make_folds.
    fit_confounder_observed_models -- function fit_confounder_observed_models(train) returning the
        n_stages fitted stage observation models for one training mask; entry k-1 predicts
        observed_through_stage[:, k] among observed_through_stage[:, k-1] from
        [observed_confounders, missing_confounders[:, :stage_column_counts[k-1]]].
    probability_estimators -- dictionary of estimator choices (names or model objects)
        for exposure_probability and exposure_observed_probability.
    link_function_suite -- resolved link function suite with g, inverse_link,
        estimate_fluctuation and estimate_outcome_model.
    backward_regressions -- list of n_stages resolved (X, y) fitting functions; entry
        r fits the stage r backward regression.
    tolerance -- absolute tolerance on each fluctuation, passed to the solver;
        None lets the built-in solvers use 1e-8 (default None).
    residual_tolerance -- bound on each weighted-mean equation error
        (default 1e-8).

    Returns:
    result -- dictionary with
        estimates: (n_targets,) mean over all rows of the targeted stage 0 predictions,
            one per target in the order of target_exposures;
        initial_stage_predictions: dictionary from stage r = 0, ..., n_stages to the (n, n_targets)
            held-out initial predictions, filled on C_r and NaN outside it;
        targeted_stage_predictions: dictionary with the same keys and shapes after targeting,
            filled on C_r and NaN outside it, so stage 0 is filled for every
            row;
        fluctuations: dictionary from stage r to its (n_targets,) pooled fluctuations;
        diagnostics: dictionary from stage r to its n_targets solver diagnostics;
        fold_models: list of n_folds per-fold model dictionaries from fit_fold_models,
            with backward_models filled;
        exposure_probability: (n, n_targets) held-out
            P(exposure = a_j | confounders, complete_case = 1), filled on rows with complete_case =
            1 and exposure = a_j and NaN elsewhere;
        exposure_observed_probability: (n,) held-out P(exposure_observed = 1 | confounders, C_s),
            filled on rows with complete_case = 1 and NaN elsewhere;
        cumulative_confounder_observed_probability: (n, n_stages+1) held-out prod_{h <= k} pi_RLh in
            column k for k = 1, ..., n_stages, filled on C_(k-1) and NaN outside it; column 0
            is 1;
        complete_case: (n,) boolean complete-case mask.
    """
    n, n_targets, n_stages = (
        len(outcome),
        len(target_exposures),
        observed_through_stage.shape[1] - 1,
    )
    check_stage_layout(missing_confounders, observed_through_stage, stage_column_counts,
                       backward_regressions)
    confounders = np.column_stack((observed_confounders, missing_confounders))
    complete_case = ~np.isnan(exposure) & observed_through_stage[:, n_stages]
    check_training_targets(exposure, target_exposures, complete_case, labels)

    # Steps 1-2 per fold: fit the probability models and outcome model on the training rows; on the
    # held-out rows, evaluate the targeting probabilities and the step 2 predictions.
    # exposure_probability: P(exposure = a_j | confounders, complete_case = 1), on
    # complete_case rows.
    # exposure_observed_probability: P(exposure_observed = 1 | confounders, C_s), on
    # complete_case rows.
    exposure_probability = np.full((n, n_targets), np.nan)
    exposure_observed_probability = np.full(n, np.nan)
    cumulative = np.ones((n, n_stages + 1))        # column k: prod_{h <= k} pi_RLh, on C_(k-1) rows
    initial_stage_predictions = {n_stages: np.full((n, n_targets), np.nan)}
    chains = []                             # each fold's training-row chain
    fold_models = []
    for fold in range(labels.max() + 1):
        test, train = labels == fold, labels != fold
        try:
            models = fit_fold_models(outcome, exposure, confounders, complete_case,
                                     observed_through_stage, train, fit_confounder_observed_models,
                                     probability_estimators,
                                     link_function_suite)
        except Exception as error:
            add_note(error, f'In the training set for fold {fold} ({train.sum()} rows).')
            raise
        fold_models.append(models)
        predict_targeting_probabilities(models, exposure, confounders, observed_confounders,
                                        missing_confounders, complete_case, observed_through_stage,
                                        stage_column_counts, target_exposures, test,
                                        exposure_probability, exposure_observed_probability,
                                        cumulative)
        predict_initial_outcome_held_out(models, confounders, observed_through_stage,
                                         target_exposures, test,
                                         initial_stage_predictions[n_stages])
        chains.append(
            {
                n_stages: predict_initial_outcome(
                    models['outcome_model'],
                    confounders,
                    train & observed_through_stage[:, n_stages],
                    target_exposures,
                )
            }
        )

    # Step 3: pooled fluctuation of the outcome predictions.
    targeted_stage_predictions, fluctuations, diagnostics = {}, {}, {}
    fluctuations[n_stages], targeted_stage_predictions[n_stages], diagnostics[n_stages] = (
        target_outcome_predictions_cross_fitted(
            outcome,
            exposure,
            complete_case,
            observed_through_stage,
            target_exposures,
            labels,
            exposure_probability,
            exposure_observed_probability,
            cumulative,
            initial_stage_predictions[n_stages],
            chains,
            link_function_suite,
            tolerance,
            residual_tolerance,
        )
    )

    # Step 4: backward recursion; (A) per-fold regressions, (B) pooled fluctuation.
    for stage in range(n_stages, 0, -1):
        initial_stage_predictions[stage - 1] = fit_previous_stage(observed_confounders,
                                                                  missing_confounders,
                                                                  observed_through_stage,
                                                                  stage_column_counts, stage,
                                                                  labels, chains,
                                                                  fold_models,
                                                                  backward_regressions[stage - 1])
        fluctuations[stage - 1], targeted_stage_predictions[stage - 1], diagnostics[stage - 1] = (
            target_previous_stage(
                targeted_stage_predictions[stage],
                initial_stage_predictions[stage - 1],
                observed_through_stage,
                stage,
                labels,
                cumulative,
                chains,
                link_function_suite,
                tolerance,
                residual_tolerance,
            )
        )

    # Step 5: empirical average of the final predictions over all subjects.
    return {
        'estimates': targeted_stage_predictions[0].mean(axis=0),
        'initial_stage_predictions': initial_stage_predictions,
        'targeted_stage_predictions': targeted_stage_predictions,
        'fluctuations': fluctuations,
        'diagnostics': diagnostics,
        'fold_models': fold_models,
        'exposure': exposure_probability,
        'exposure_observed': exposure_observed_probability,
        'cumulative_confounder_observed_probability': cumulative,
        'R': complete_case,
    }
