"""Fold assignment and the shared cross-fitting engine for CV-TMLE-A/B.

CV-TMLE-A and CV-TMLE-B are implemented similarly to the CV-TMLE of Zheng
and van der Laan (2011), but for TMLE-A and TMLE-B: every nuisance function
is fitted on the training folds and used for targeting and inference only
through its held-out predictions.
Each targeting step solves ONE pooled fluctuation (one epsilon per target)
over its eligible rows, pooled across folds, as in the pooled form of
CV-TMLE (Levy, arXiv 1811.04573).

TMLE-A and TMLE-B share one structure, so one engine runs both. The
confounder-observation process has s stages with cumulative masks
observed_through_stage[:, 0] (everyone), ..., observed_through_stage[:, s]
(all confounders observed). Stage k uses the first m[k] columns of missing_confounders:
    TMLE-A: s = 1, m = [0, q]   (one joint all_confounders_observed stage given
            observed_confounders)
    TMLE-B: s = q, m = [0, 1, ..., q]; with lookback, entries may be smaller,
            e.g. [0, 1, 2, 2, 4] when stage 4 looks back 2 columns
The observation model for stage k predicts observed_through_stage[:, k] among
observed_through_stage[:, k-1] from
[observed_confounders, missing_confounders[:, :m[k-1]]], and the backward regression for stage k-1
regresses the stage-k pseudo-outcome on [1, observed_confounders, missing_confounders[:, :m[k-1]]].

Backward regressions are cross-fitted by giving each fold its own training
chain: fold v's pseudo-outcome on its training rows is built from fold v's
own models plus the pooled fluctuation scalars. Fold v's data therefore
enter fold v's nuisances only through those finite-dimensional scalars.
"""

import numpy as np

from .probability_helpers import add_note, fit_pi_A, fit_pi_RA, predict_class_probability
from .outcome_helpers import fit_eta_1, predict_T_1_initial
from .link_function_suites import check_epsilon_solution, warn_inverse_link_boundaries


def make_folds(n, folds=5, strata=None, random_state=None, groups=None):
    """Assign every row to one cross-fitting fold.

    With an integer number of folds, rows are shuffled within each stratum and
    dealt round-robin, so every fold gets a near-equal share of each stratum.
    A scikit-learn splitter's split(X, y, groups) receives the stratum codes as
    y (so StratifiedKFold stratifies on them) and groups; its test sets must
    cover every row exactly once, with each training set the rest of the rows.

    Keyword arguments:
    n -- number of rows to assign.
    folds -- the number of folds K, an integer from 2 to n; an (n,) array of
        sortable fold labels with at least 2 distinct values, relabelled to
        0, ..., K-1 in sorted order; or a scikit-learn splitter (an object with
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
    labels -- (n,) integer array of fold labels 0, ..., K-1. Row i is held out
        in fold labels[i] and is a training row for every other fold.
    """
    if hasattr(folds, 'split'):
        return _labels_from_splitter(folds, n, strata, groups)
    if groups is not None:
        raise ValueError('groups is used only with a scikit-learn splitter such as GroupKFold.')
    if np.ndim(folds) == 0:
        K = int(folds)
        if K != folds or K < 2:
            raise ValueError('folds must be an integer of at least 2 or an array of labels.')
        if K > n:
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
            labels[rows] = (start + np.arange(rows.size)) % K
            start = (start + rows.size) % K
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
    for v, (train, test) in enumerate(splitter.split(np.zeros((n, 1)), codes, groups)):
        test = rows[test]
        if np.any(labels[test] >= 0):
            raise ValueError('The splitter put a row in more than one test fold.')
        if not np.array_equal(np.sort(rows[train]), np.setdiff1d(rows, test)):
            raise ValueError('Each training set must be every row outside its test fold.')
        labels[test] = v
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
    observed_through_stage -- (n, s+1) boolean cumulative observation masks (see the module
        docstring); observed_through_stage[:, k] marks rows observed through stage k.

    Returns:
    strata -- (n, s+2) float array
        [exposure code, observed_through_stage[:, 0], ..., observed_through_stage[:, s]], one row
        per subject, to pass to make_folds.
    """
    exposure_code = np.where(np.isnan(exposure), np.inf, exposure)
    return np.column_stack((exposure_code, observed_through_stage))


def _stage_features(observed_confounders, missing_confounders, m, rows):
    """Build a stage's predictors [observed_confounders, missing_confounders[:, :m]] on the selected
    rows.

    Keyword arguments:
    observed_confounders -- (n, p) fully observed confounders.
    missing_confounders -- (n, q) partially missing confounders, in stage order.
    m -- number of leading missing_confounders columns to include (m[k-1] for stage k).
    rows -- (n,) boolean mask of the rows to keep.

    Returns:
    X -- (rows.sum(), p + m) array [observed_confounders, missing_confounders[:, :m]] on the
        selected rows, without an intercept column.
    """
    return np.column_stack((observed_confounders[rows], missing_confounders[rows, :m]))


def _solve(link_function_suite, k, offset, weights, tolerance, residual_tolerance):
    """Solve one pooled targeting equation for epsilon and check the solution.

    Keyword arguments:
    link_function_suite -- resolved link function suite; uses estimate_epsilon
        and g_inverse.
    k -- scalar weighted-sum target, sum(weights * response) over the fitting
        rows (not a stage index).
    offset -- (n_fit,) initial predictions on the link scale, g(initial), on the
        fitting rows.
    weights -- (n_fit,) positive inverse-probability weights on the fitting rows.
    tolerance -- absolute tolerance on epsilon, passed to the solver; None
        lets the built-in solvers use 1e-8.
    residual_tolerance -- bound on the weighted-mean equation error, checked
        after the solve.

    Returns:
    epsilon -- scalar fluctuation, an intercept on the link scale solving
        sum(weights * g_inverse(offset + epsilon)) = k.
    diagnostic -- dictionary from check_epsilon_solution: epsilon_tolerance,
        residual_tolerance, the achieved weighted_mean_error and converged.
    """
    epsilon = link_function_suite['estimate_epsilon'](
        k, offset, weights, link_function_suite['g_inverse'], tolerance=tolerance,
    )
    diagnostic = check_epsilon_solution(
        k, offset, weights, epsilon, link_function_suite['g_inverse'],
        tolerance, residual_tolerance,
    )
    return epsilon, diagnostic


def _update(link_function_suite, initial, epsilon, context):
    """Apply a fluctuation to initial predictions: g_inverse(g(initial) + epsilon).

    Raises ValueError on nonfinite link values or updated predictions, and warns
    when expit predictions round to exactly 0 or 1 or exp predictions underflow
    to 0. No clipping is applied.

    Keyword arguments:
    link_function_suite -- resolved link function suite; uses g and g_inverse.
    initial -- 1D array of initial predictions on the outcome-mean scale.
    epsilon -- scalar fluctuation from _solve.
    context -- short label for the boundary warning, such as
        'T_2 update for target column 0'.

    Returns:
    updated -- array shaped like initial, holding the targeted predictions on
        the outcome-mean scale.
    """
    offsets = link_function_suite['g'](initial)
    if not np.isfinite(offsets).all():
        raise ValueError('Initial predictions must have finite link values; no clipping is applied.')
    updated = link_function_suite['g_inverse'](offsets + epsilon)
    if not np.isfinite(updated).all():
        raise ValueError('The inverse link overflowed or produced nonfinite predictions.')
    warn_inverse_link_boundaries(updated, link_function_suite['g_inverse'], context)
    return updated


def _inverse_weights(denominator):
    """Turn probability products into finite targeting weights.

    Keyword arguments:
    denominator -- 1D array of probability products on the fitting rows:
        pi_A[rows, j] * pi_RA[rows] * cumulative[rows, s] with
        rows = complete_case & (exposure == a_j) in step 3, or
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


def _shift_chains(chains, labels, observed, stage, j, epsilon, link_function_suite):
    """Add one pooled fluctuation to every fold's training chain, in place.

    Each fold's chain holds that fold's own initial predictions on its own
    training rows. Adding the pooled fluctuation (estimated from the held-out
    rows of all folds) on the link scale targets them, so fold v's next
    backward regression is fitted to targeted pseudo-outcomes from fold v's
    own models and the pooled fluctuations.

    Keyword arguments:
    chains -- list with one dictionary per fold; chains[v][r] is an (n, J)
        array of fold v's stage-r predictions, filled on fold v's training rows
        observed through stage r and NaN elsewhere.
    labels -- (n,) fold labels 0, ..., K-1 from make_folds.
    observed -- (n,) boolean mask observed_through_stage[:, stage] of rows on which stage
        predictions exist.
    stage -- the stage r whose chain entries are updated.
    j -- target column, an index into a.
    epsilon -- scalar pooled fluctuation for this stage and target.
    link_function_suite -- resolved link function suite; uses g and g_inverse.

    Returns:
    None; chains[v][stage][:, j] is updated on fold v's training rows within
        observed, for every fold v.
    """
    for v, chain in enumerate(chains):
        rows = (labels != v) & observed
        chain[stage][rows, j] = link_function_suite['g_inverse'](
            link_function_suite['g'](chain[stage][rows, j]) + epsilon)


def check_stage_layout(missing_confounders, observed_through_stage, m, backward_regressions):
    """Check that the stage layout m, the masks observed_through_stage and the backward regressions
    agree.

    Raises ValueError if the lengths disagree, if m is not nondecreasing within
    0, ..., q, or if a row observed through stage k is missing any of the first
    m[k] missing_confounders columns.

    Keyword arguments:
    missing_confounders -- (n, q) partially missing confounders, np.nan where missing.
    observed_through_stage -- (n, s+1) boolean cumulative observation masks;
        observed_through_stage[:, 0] is all True and observed_through_stage[:, k] marks rows
        observed through stage k.
    m -- list of s+1 nondecreasing column counts; m[k-1] columns of missing_confounders are
        the predictors of the stage k pi_RL model and of the stage k-1 backward
        regression, and rows in observed_through_stage[:, k] must have the first m[k] observed.
    backward_regressions -- list of s resolved fitting functions, one per
        backward stage.

    Returns:
    None.
    """
    s = observed_through_stage.shape[1] - 1
    if len(m) != s + 1 or len(backward_regressions) != s:
        raise ValueError(f'With {s} stages, m needs {s + 1} entries and backward_regressions {s}.')
    if any(later < earlier for earlier,
           later in zip(m, m[1:])) or not 0 <= m[0] <= m[-1] <= missing_confounders.shape[1]:
        raise ValueError('m must be nondecreasing and between 0 and the number of missing_confounders columns.')
    if any(np.isnan(missing_confounders[observed_through_stage[:, k], :m[k]]).any() for k in range(s + 1)):
        raise ValueError('m uses missing_confounders columns that are missing for rows observed through that stage.')


def check_training_targets(exposure, target_exposures, complete_case, labels):
    """Check that each fold's training set has complete cases with every target.

    Raises ValueError naming the first fold and target with none, since that
    fold's pi_A model would have no class for the target.

    Keyword arguments:
    exposure -- (n,) exposure, np.nan where missing.
    target_exposures -- (J,) target exposure values.
    complete_case -- (n,) boolean complete-case mask: exposure observed and every confounder
        observed.
    labels -- (n,) fold labels 0, ..., K-1.

    Returns:
    None.
    """
    for v in range(labels.max() + 1):
        missing_targets = ~np.isin(target_exposures, exposure[(labels != v) & complete_case])
        if missing_targets.any():
            raise ValueError(
                f'Training set for fold {v} has no complete cases with exposure '
                f'{target_exposures[missing_targets][0]!r}; use fewer folds or other fold labels.'
            )


def fit_fold_models(outcome, exposure, confounders, complete_case, observed_through_stage, train,
                    fit_pi_RL, pi_estimators, link_function_suite):
    """Steps 1-2 (fit): fit one fold's pi models and eta_1 on its training rows.

    Keyword arguments:
    outcome -- (n,) outcome.
    exposure -- (n,) exposure, np.nan where missing.
    confounders -- (n, p+q) all confounders [observed_confounders, missing_confounders], np.nan
        where missing.
    complete_case -- (n,) boolean complete-case mask: exposure observed and
        observed_through_stage[:, s].
    observed_through_stage -- (n, s+1) boolean cumulative observation masks.
    train -- (n,) boolean mask of this fold's training rows (labels != v).
    fit_pi_RL -- function fit_pi_RL(train) returning the list of s fitted
        stage observation models for a training mask.
    pi_estimators -- dictionary of estimator choices (names or model objects)
        with keys pi_A and pi_RA; pi_RL is fitted by fit_pi_RL.
    link_function_suite -- resolved link function suite; uses estimate_eta_1.

    Returns:
    models -- dictionary of this fold's fitted models:
        pi_A: P(exposure = a | confounders, complete_case = 1), fitted on training complete cases;
        pi_RA: P(exposure_observed = 1 | confounders, C_s), fitted on training rows in C_s, or
            AlwaysObserved when all of them have exposure observed;
        pi_RL: list of s stage models, entry k-1 predicting observed_through_stage[:, k] among
            observed_through_stage[:, k-1];
        eta_1: the initial outcome model for E(outcome | exposure, confounders, complete_case = 1),
            fitted on training complete cases (train & complete_case);
        eta_backward: an empty dictionary that fit_T_k_minus_1 fills, keyed by
            stage r, with one backward model per target.
    """
    s = observed_through_stage.shape[1] - 1
    models = {
        'pi_A': fit_pi_A(exposure[train], confounders[train], complete_case[train],
                         pi_estimators['pi_A']),
        'pi_RA': fit_pi_RA(~np.isnan(exposure[train]), confounders[train],
                           observed_through_stage[train, s], pi_estimators['pi_RA']),
        'pi_RL': fit_pi_RL(train),
    }
    if len(models['pi_RL']) != s:
        raise ValueError(f'fit_pi_RL must return {s} stage models.')
    models['eta_1'] = fit_eta_1(outcome[train], exposure[train], confounders[train],
                                complete_case[train], link_function_suite)
    models['eta_backward'] = {}
    return models


def predict_targeting_probabilities(models, exposure, confounders, observed_confounders,
                                    missing_confounders, complete_case, observed_through_stage, m,
                                    target_exposures, test,
                                    pi_A, pi_RA, cumulative):
    """Steps 3 and 4(B): fill fold v's held-out targeting probabilities in place.

    The pi models are fitted in step 1 (fit_fold_models); this evaluates fold
    v's models on fold v's rows only, so every row's weight comes from models
    that did not see it. For target a_j, step 3 weights by
    1 / (pi_A[:, j] * pi_RA * cumulative[:, s]); step 4(B) for stage k-1 weights
    by 1 / cumulative[:, k].

    Keyword arguments:
    models -- fold v's fitted models from fit_fold_models.
    exposure -- (n,) exposure, np.nan where missing.
    confounders -- (n, p+q) all confounders [observed_confounders, missing_confounders].
    observed_confounders -- (n, p) fully observed confounders.
    missing_confounders -- (n, q) partially missing confounders, in stage order.
    complete_case -- (n,) boolean complete-case mask.
    observed_through_stage -- (n, s+1) boolean cumulative observation masks.
    m -- list of s+1 column counts; the stage k pi_RL model uses
        missing_confounders[:, :m[k-1]].
    target_exposures -- (J,) target exposure values.
    test -- (n,) boolean mask of fold v's held-out rows (labels == v).
    pi_A -- (n, J) array, written on held-out rows with complete_case = 1 and exposure = a_j:
        pi_A(confounders) = P(exposure = a_j | confounders, complete_case = 1) in column j. Other
        entries are left as they are (NaN as the caller initialises them).
    pi_RA -- (n,) array, written on held-out rows with complete_case = 1:
        pi_RA(confounders) = P(exposure_observed = 1 | confounders, C_s).
    cumulative -- (n, s+1) array initialised to ones. For k = 1, ..., s,
        column k is written with prod_{h <= k} pi_RLh on held-out rows observed
        through stage k-1, and set to NaN on held-out rows that never reach
        stage k-1. Column 0 stays 1.

    Returns:
    None; pi_A, pi_RA and cumulative are filled in place.
    """
    s = observed_through_stage.shape[1] - 1
    rows = test & complete_case
    if rows.any():
        pi_RA[rows] = predict_class_probability(models['pi_RA'], confounders[rows], True)
    for j, target_exposure in enumerate(target_exposures):
        rows = test & complete_case & (exposure == target_exposure)
        if not rows.any():          # no held-out rows need this target
            continue
        pi_A[rows, j] = predict_class_probability(models['pi_A'], confounders[rows],
                                                  target_exposure)
    for k in range(1, s + 1):
        rows = test & observed_through_stage[:, k - 1]
        if rows.any():
            cumulative[rows, k] = cumulative[rows, k - 1] * predict_class_probability(
                models['pi_RL'][k - 1],
                _stage_features(observed_confounders, missing_confounders, m[k - 1], rows), True)
        cumulative[test & ~observed_through_stage[:, k - 1], k] = np.nan


def predict_T_s_initial(models, confounders, observed_through_stage, target_exposures, test,
                        T_s_initial):
    """Step 2 (predict): fill fold v's held-out rows of T_s_initial, in place.

    Evaluates fold v's eta_1 at exposure = a_j for each target, on every held-out row
    with all confounders observed (C_s), including rows with exposure missing or
    different from a_j, because step 3 updates T_s on all of C_s.

    Keyword arguments:
    models -- fold v's fitted models; uses eta_1.
    confounders -- (n, p+q) all confounders [observed_confounders, missing_confounders].
    observed_through_stage -- (n, s+1) boolean cumulative observation masks; only
        observed_through_stage[:, s] is used.
    target_exposures -- (J,) target exposure values.
    test -- (n,) boolean mask of fold v's held-out rows (labels == v).
    T_s_initial -- (n, J) array; column j is written on held-out rows in C_s
        with fold v's prediction of E(outcome | exposure = a_j, confounders, complete_case = 1).

    Returns:
    None; T_s_initial is filled in place.
    """
    rows = test & observed_through_stage[:, -1]
    if rows.any():
        T_s_initial[rows] = predict_T_1_initial(models['eta_1'], confounders, rows,
                                                target_exposures)[rows]


def target_T_s(outcome, exposure, complete_case, observed_through_stage, target_exposures, labels,
               pi_A, pi_RA, cumulative, T_s_initial, chains,
               link_function_suite, tolerance=None, residual_tolerance=1e-8):
    """Step 3: one pooled fluctuation per target for the outcome predictions.

    For target a_j the fluctuation is fitted on complete cases with exposure = a_j,
    pooled across folds, with offset g(T_s_initial) and weight
    1 / (pi_A * pi_RA * prod_h pi_RLh) from held-out predictions. It then
    updates every row observed through the last stage (C_s), including rows
    whose exposure is missing or differs from a_j. Each fold's training chain at stage
    s gets the same fluctuation.

    Keyword arguments:
    outcome -- (n,) outcome.
    exposure -- (n,) exposure, np.nan where missing.
    complete_case -- (n,) boolean complete-case mask.
    observed_through_stage -- (n, s+1) boolean cumulative observation masks.
    target_exposures -- (J,) target exposure values.
    labels -- (n,) fold labels 0, ..., K-1.
    pi_A -- (n, J) held-out P(exposure = a_j | confounders, complete_case = 1), from
        predict_targeting_probabilities.
    pi_RA -- (n,) held-out P(exposure_observed = 1 | confounders, C_s).
    cumulative -- (n, s+1) held-out cumulative products of the stage
        observation probabilities; column s is used.
    T_s_initial -- (n, J) held-out initial predictions from
        predict_T_s_initial, filled on C_s.
    chains -- list of per-fold training chains; chains[v][s] is updated in
        place.
    link_function_suite -- resolved link function suite; uses g, g_inverse and
        estimate_epsilon.
    tolerance -- absolute tolerance on each epsilon, passed to the solver;
        None lets the built-in solvers use 1e-8 (default None).
    residual_tolerance -- bound on each weighted-mean equation error
        (default 1e-8).

    Returns:
    fluctuations -- (J,) pooled epsilon for each target, in the order of target_exposures.
    T_s_updated -- (n, J) targeted predictions, filled on C_s and NaN elsewhere.
    diagnostics -- list of J dictionaries from check_epsilon_solution.
    """
    s = observed_through_stage.shape[1] - 1
    T_s_updated = np.full_like(T_s_initial, np.nan)
    fluctuations = np.empty(len(target_exposures))
    diagnostics = []
    for j, target_exposure in enumerate(target_exposures):
        selected = complete_case & (exposure == target_exposure)
        weights = _inverse_weights(pi_A[selected, j] * pi_RA[selected] * cumulative[selected, s])
        offset = link_function_suite['g'](T_s_initial[selected, j])
        fluctuations[j], diagnostic = _solve(
            link_function_suite, np.sum(weights * outcome[selected]), offset, weights,
            tolerance, residual_tolerance)
        diagnostics.append(diagnostic)
        rows = observed_through_stage[:, s]
        T_s_updated[rows, j] = _update(link_function_suite, T_s_initial[rows, j],
                                       fluctuations[j],
                                       f'T_{s} update for exposure {target_exposure!r}')
        _shift_chains(chains, labels, observed_through_stage[:, s], s, j, fluctuations[j],
                      link_function_suite)
    return fluctuations, T_s_updated, diagnostics


def fit_T_k_minus_1(observed_confounders, missing_confounders, observed_through_stage, m, k, labels,
                    chains, fold_models, estimate_regression):
    """Step 4(A): fit each fold's stage k-1 backward regressions.

    Fold v regresses its own training chain at stage k (its targeted stage-k
    predictions on its training rows) on [1, observed_confounders, missing_confounders[:, :m[k-1]]],
    over its training rows observed through stage k, with one model per target. Each
    model then predicts on fold v's held-out rows observed through stage k-1,
    which form the returned initial predictions, and on fold v's training rows
    observed through stage k-1, which become chains[v][k-1]. Once
    target_T_k_minus_1 adds the pooled fluctuation, chains[v][k-1] is the
    response for the next backward regression, if one remains.

    Keyword arguments:
    observed_confounders -- (n, p) fully observed confounders.
    missing_confounders -- (n, q) partially missing confounders, in stage order.
    observed_through_stage -- (n, s+1) boolean cumulative observation masks.
    m -- list of s+1 column counts; this stage uses missing_confounders[:, :m[k-1]].
    k -- the stage whose targeted predictions are regressed, 1, ..., s; the
        fitted models are for stage k-1.
    labels -- (n,) fold labels 0, ..., K-1.
    chains -- list of per-fold training chains; chains[v][k] is read and
        chains[v][k-1] is created.
    fold_models -- list of per-fold model dictionaries;
        fold_models[v]['eta_backward'][k-1] is set to fold v's list of J models.
    estimate_regression -- resolved fitting function (X, y) returning a model
        whose predict(X) gives means, used for this stage.

    Returns:
    T_initial -- (n, J) held-out initial predictions for stage k-1, filled on
        C_(k-1) and NaN elsewhere.
    """
    r = k - 1
    n, J = len(labels), chains[0][k].shape[1]
    T_initial = np.full((n, J), np.nan)
    for v, chain in enumerate(chains):
        test, train = labels == v, labels != v
        fit_rows = train & observed_through_stage[:, k]
        if not fit_rows.any():
            raise ValueError(f'Training set for fold {v} has no rows observed through stage {k}.')
        if not np.isfinite(chain[k][fit_rows]).all():
            raise ValueError('Training pseudo-outcomes must be finite on the fitting sample.')
        test_rows, train_rows = test & observed_through_stage[:, r], train & observed_through_stage[:, r]
        X_fit, X_test, X_train = (
            np.column_stack((np.ones(rows.sum()),
                             _stage_features(observed_confounders, missing_confounders, m[r],
                                             rows)))
            for rows in (fit_rows, test_rows, train_rows))
        chain[r] = np.full((n, J), np.nan)
        stage_models = []
        for j in range(J):
            try:
                model = estimate_regression(X_fit, chain[k][fit_rows, j])
            except Exception as error:
                add_note(error, f'While fitting the stage {r} backward regression for target '
                                f'column {j} on {fit_rows.sum()} training rows of fold {v}.')
                raise
            stage_models.append(model)
            if test_rows.any():
                T_initial[test_rows, j] = model.predict(X_test)
            chain[r][train_rows, j] = model.predict(X_train)
        fold_models[v]['eta_backward'][r] = stage_models
    return T_initial


def target_T_k_minus_1(T_k_updated, T_initial, observed_through_stage, k, labels, cumulative,
                       chains,
                       link_function_suite, tolerance=None, residual_tolerance=1e-8):
    """Step 4(B): one pooled fluctuation per target for stage k-1.

    The fluctuation is fitted on rows observed through stage k, with the
    updated T_k as the response, offset g(T_initial) and weight
    1 / prod_{h <= k} pi_RLh from held-out predictions; no exposure probability
    enters. It then updates every row observed through stage k-1. Each fold's
    training chain at stage k-1 gets the same fluctuation.

    Keyword arguments:
    T_k_updated -- (n, J) targeted stage-k predictions, finite on C_k.
    T_initial -- (n, J) held-out initial stage k-1 predictions from
        fit_T_k_minus_1, filled on C_(k-1).
    observed_through_stage -- (n, s+1) boolean cumulative observation masks.
    k -- the stage whose updated predictions are the response, 1, ..., s.
    labels -- (n,) fold labels 0, ..., K-1.
    cumulative -- (n, s+1) held-out cumulative products of the stage
        observation probabilities; column k is used.
    chains -- list of per-fold training chains; chains[v][k-1] is updated in
        place.
    link_function_suite -- resolved link function suite; uses g, g_inverse and
        estimate_epsilon.
    tolerance -- absolute tolerance on each epsilon, passed to the solver;
        None lets the built-in solvers use 1e-8 (default None).
    residual_tolerance -- bound on each weighted-mean equation error
        (default 1e-8).

    Returns:
    fluctuations -- (J,) pooled epsilon for each target column.
    T_updated -- (n, J) targeted stage k-1 predictions, filled on C_(k-1) and
        NaN elsewhere.
    diagnostics -- list of J dictionaries from check_epsilon_solution.
    """
    r = k - 1
    selected = observed_through_stage[:, k]
    weights = _inverse_weights(cumulative[selected, k])
    if not np.isfinite(T_k_updated[selected]).all():
        raise ValueError('Updated pseudo-outcomes must be finite on the fitting sample.')
    T_updated = np.full_like(T_initial, np.nan)
    fluctuations = np.empty(T_initial.shape[1])
    diagnostics = []
    for j in range(T_initial.shape[1]):
        offset = link_function_suite['g'](T_initial[selected, j])
        if not np.isfinite(offset).all():
            raise ValueError('Initial predictions must have finite link values; no clipping is applied.')
        fluctuations[j], diagnostic = _solve(
            link_function_suite, np.sum(weights * T_k_updated[selected, j]),
            offset, weights, tolerance, residual_tolerance)
        diagnostics.append(diagnostic)
        rows = observed_through_stage[:, r]
        T_updated[rows, j] = _update(link_function_suite, T_initial[rows, j],
                                     fluctuations[j], f'T_{r} update for target column {j}')
        _shift_chains(chains, labels, observed_through_stage[:, r], r, j, fluctuations[j],
                      link_function_suite)
    return fluctuations, T_updated, diagnostics


def cross_fit_missing_data_tmle(outcome, exposure, observed_confounders, missing_confounders,
                                target_exposures, observed_through_stage, m, labels, fit_pi_RL,
                                pi_estimators,
                                link_function_suite, backward_regressions,
                                tolerance=None, residual_tolerance=1e-8):
    """Run cross-fitted TMLE-A or TMLE-B on validated inputs.

    CVTMLEA and CVTMLEB validate the inputs and call this engine; see the
    module docstring for the stage layout.

    Keyword arguments:
    outcome -- (n,) finite outcome.
    exposure -- (n,) exposure, np.nan where missing.
    observed_confounders -- (n, p) fully observed confounders.
    missing_confounders -- (n, q) partially missing confounders, np.nan where missing; for
        TMLE-B their column order is the stage order.
    target_exposures -- (J,) distinct target exposure values.
    observed_through_stage -- (n, s+1) boolean cumulative observation masks:
        observed_through_stage[:, 0] is all True and observed_through_stage[:, k] marks rows
        observed through stage k. TMLE-A has s = 1, with observed_through_stage[:, 1] marking rows
        with every missing_confounders column observed.
    m -- list of s+1 column counts: [0, q] for TMLE-A, [0, 1, ..., q] (or
        smaller entries with lookback) for TMLE-B.
    labels -- (n,) fold labels 0, ..., K-1 from make_folds.
    fit_pi_RL -- function fit_pi_RL(train) returning the s fitted stage
        observation models for one training mask; entry k-1 predicts observed_through_stage[:, k]
        among observed_through_stage[:, k-1] from
        [observed_confounders, missing_confounders[:, :m[k-1]]].
    pi_estimators -- dictionary of estimator choices (names or model objects)
        for pi_A and pi_RA.
    link_function_suite -- resolved link function suite with g, g_inverse,
        estimate_epsilon and estimate_eta_1.
    backward_regressions -- list of s resolved (X, y) fitting functions; entry
        r fits the stage r backward regression.
    tolerance -- absolute tolerance on each epsilon, passed to the solver;
        None lets the built-in solvers use 1e-8 (default None).
    residual_tolerance -- bound on each weighted-mean equation error
        (default 1e-8).

    Returns:
    result -- dictionary with
        estimates: (J,) mean over all rows of the targeted stage 0 predictions,
            one per target in the order of target_exposures;
        T_initial: dictionary from stage r = 0, ..., s to the (n, J) held-out
            initial predictions, filled on C_r and NaN outside it;
        T_updated: dictionary with the same keys and shapes after targeting,
            filled on C_r and NaN outside it, so stage 0 is filled for every
            row;
        fluctuations: dictionary from stage r to its (J,) pooled epsilons;
        diagnostics: dictionary from stage r to its J solver diagnostics;
        fold_models: list of K per-fold model dictionaries from fit_fold_models,
            with eta_backward filled;
        pi_A: (n, J) held-out P(exposure = a_j | confounders, complete_case = 1), filled on rows
            with complete_case = 1 and exposure = a_j and NaN elsewhere;
        pi_RA: (n,) held-out P(exposure_observed = 1 | confounders, C_s), filled on rows with
            complete_case = 1 and NaN elsewhere;
        pi_RL_cumulative: (n, s+1) held-out prod_{h <= k} pi_RLh in column k
            for k = 1, ..., s, filled on C_(k-1) and NaN outside it; column 0
            is 1;
        complete_case: (n,) boolean complete-case mask.
    """
    n, J, s = len(outcome), len(target_exposures), observed_through_stage.shape[1] - 1
    check_stage_layout(missing_confounders, observed_through_stage, m, backward_regressions)
    confounders = np.column_stack((observed_confounders, missing_confounders))
    complete_case = ~np.isnan(exposure) & observed_through_stage[:, s]
    check_training_targets(exposure, target_exposures, complete_case, labels)

    # Steps 1-2 per fold: fit the pi models and eta_1 on the training rows; on the
    # held-out rows, evaluate the targeting probabilities and the step 2 predictions.
    # pi_A: P(exposure = a_j | confounders, complete_case = 1), on complete_case rows.
    # pi_RA: P(exposure_observed = 1 | confounders, C_s), on complete_case rows.
    pi_A = np.full((n, J), np.nan)
    pi_RA = np.full(n, np.nan)
    cumulative = np.ones((n, s + 1))        # column k: prod_{h <= k} pi_RLh, on C_(k-1) rows
    T_initial = {s: np.full((n, J), np.nan)}
    chains = []                             # each fold's training-row chain
    fold_models = []
    for v in range(labels.max() + 1):
        test, train = labels == v, labels != v
        try:
            models = fit_fold_models(outcome, exposure, confounders, complete_case,
                                     observed_through_stage, train, fit_pi_RL, pi_estimators,
                                     link_function_suite)
        except Exception as error:
            add_note(error, f'In the training set for fold {v} ({train.sum()} rows).')
            raise
        fold_models.append(models)
        predict_targeting_probabilities(models, exposure, confounders, observed_confounders,
                                        missing_confounders, complete_case, observed_through_stage,
                                        m, target_exposures, test,
                                        pi_A, pi_RA, cumulative)
        predict_T_s_initial(models, confounders, observed_through_stage, target_exposures, test,
                            T_initial[s])
        chains.append({s: predict_T_1_initial(models['eta_1'], confounders,
                                              train & observed_through_stage[:, s],
                                              target_exposures)})

    # Step 3: pooled fluctuation of the outcome predictions.
    T_updated, fluctuations, diagnostics = {}, {}, {}
    fluctuations[s], T_updated[s], diagnostics[s] = target_T_s(
        outcome, exposure, complete_case, observed_through_stage, target_exposures, labels, pi_A,
        pi_RA, cumulative, T_initial[s], chains,
        link_function_suite, tolerance, residual_tolerance)

    # Step 4: backward recursion; (A) per-fold regressions, (B) pooled fluctuation.
    for k in range(s, 0, -1):
        T_initial[k - 1] = fit_T_k_minus_1(observed_confounders, missing_confounders,
                                           observed_through_stage, m, k, labels, chains,
                                           fold_models,
                                           backward_regressions[k - 1])
        fluctuations[k - 1], T_updated[k - 1], diagnostics[k - 1] = target_T_k_minus_1(
            T_updated[k], T_initial[k - 1], observed_through_stage, k, labels, cumulative, chains,
            link_function_suite, tolerance, residual_tolerance)

    # Step 5: empirical average of the final predictions over all subjects.
    return {
        'estimates': T_updated[0].mean(axis=0),
        'T_initial': T_initial,
        'T_updated': T_updated,
        'fluctuations': fluctuations,
        'diagnostics': diagnostics,
        'fold_models': fold_models,
        'pi_A': pi_A,
        'pi_RA': pi_RA,
        'pi_RL_cumulative': cumulative,
        'R': complete_case,
    }
