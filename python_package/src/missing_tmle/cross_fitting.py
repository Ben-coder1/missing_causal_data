"""Fold assignment and the shared cross-fitting engine for CV-TMLE-A/B.

Both cross-fitted estimators follow the CV-TMLE idea of Zheng and van der
Laan (2011): every nuisance function is fitted on the training folds and
used for targeting and inference only through its held-out predictions.
Each targeting step solves ONE pooled fluctuation (one epsilon per target)
over its eligible rows, pooled across folds, as in the pooled form of
CV-TMLE (Levy, arXiv 1811.04573).

TMLE-A and TMLE-B share one structure, so one engine runs both. The
confounder-observation process has s stages with cumulative masks
C[:, 0] (everyone), ..., C[:, s] (all confounders observed). Stage k uses
the first m[k] columns of L_M:
    TMLE-A: s = 1, m = [0, q]   (one joint R_L stage given L_O)
    TMLE-B: s = q, m = [0, 1, ..., q]; with lookback, entries may be smaller,
            e.g. [0, 1, 2, 2, 4] when stage 4 looks back 2 columns
The observation model for stage k predicts C[:, k] among C[:, k-1] from
[L_O, L_M[:, :m[k-1]]], and the backward regression for stage k-1
regresses the stage-k pseudo-outcome on [1, L_O, L_M[:, :m[k-1]]].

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
    """Return integer fold labels 0, ..., K-1 of shape (n,).

    folds is the number of folds K (at least 2), an array of n fold labels
    of any type, which is relabelled to 0, ..., K-1 in sorted order, or a
    scikit-learn splitter (an object with split, such as KFold,
    StratifiedKFold or GroupKFold). With an integer, rows are shuffled within
    each stratum (rows sharing a value of strata, an (n,) or (n, d) array) and
    dealt round-robin, so every fold gets a near-equal share of each stratum.
    A splitter's split(X, y, groups) receives the stratum codes as y (so
    StratifiedKFold stratifies on them) and groups; random_state is not used,
    so set the splitter's own. Its test sets must cover every row exactly once,
    with each training set the rest of the rows.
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
    """Fold labels from a scikit-learn splitter, checking it partitions the rows."""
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


def default_strata(A, C):
    """Stratify on the observation pattern and the observed exposure value."""
    A_code = np.where(np.isnan(A), np.inf, A)
    return np.column_stack((A_code, C))


def _stage_features(L_O, L_M, m, rows):
    return np.column_stack((L_O[rows], L_M[rows, :m]))


def _solve(link_function_suite, k, offset, weights, tolerance, residual_tolerance):
    epsilon = link_function_suite['estimate_epsilon'](
        k, offset, weights, link_function_suite['g_inverse'], tolerance=tolerance,
    )
    diagnostic = check_epsilon_solution(
        k, offset, weights, epsilon, link_function_suite['g_inverse'],
        tolerance, residual_tolerance,
    )
    return epsilon, diagnostic


def _update(link_function_suite, initial, epsilon, context):
    offsets = link_function_suite['g'](initial)
    if not np.isfinite(offsets).all():
        raise ValueError('Initial predictions must have finite link values; no clipping is applied.')
    updated = link_function_suite['g_inverse'](offsets + epsilon)
    if not np.isfinite(updated).all():
        raise ValueError('The inverse link overflowed or produced nonfinite predictions.')
    warn_inverse_link_boundaries(updated, link_function_suite['g_inverse'], context)
    return updated


def _inverse_weights(denominator):
    """1 / denominator, refusing a zero probability product or an infinite weight."""
    if np.any(denominator == 0):
        raise ValueError('Targeting probability product underflowed to zero.')
    with np.errstate(over='ignore'):
        weights = 1 / denominator
    if not np.isfinite(weights).all():
        raise ValueError('Targeting weights must be finite; inverse probabilities overflowed.')
    return weights


def _shift_chains(chains, labels, observed, stage, j, epsilon, link_function_suite):
    """Add a pooled fluctuation to every fold's training chain for one target."""
    for v, chain in enumerate(chains):
        rows = (labels != v) & observed
        chain[stage][rows, j] = link_function_suite['g_inverse'](
            link_function_suite['g'](chain[stage][rows, j]) + epsilon)


def check_stage_layout(L_M, C, m, backward_regressions):
    """Check that m, the stage masks C and the backward regressions agree."""
    s = C.shape[1] - 1
    if len(m) != s + 1 or len(backward_regressions) != s:
        raise ValueError(f'With {s} stages, m needs {s + 1} entries and backward_regressions {s}.')
    if any(later < earlier for earlier, later in zip(m, m[1:])) or not 0 <= m[0] <= m[-1] <= L_M.shape[1]:
        raise ValueError('m must be nondecreasing and between 0 and the number of L_M columns.')
    if any(np.isnan(L_M[C[:, k], :m[k]]).any() for k in range(s + 1)):
        raise ValueError('m uses L_M columns that are missing for rows observed through that stage.')


def check_training_targets(A, a, R, labels):
    """Every fold's training set needs complete cases with each target exposure."""
    for v in range(labels.max() + 1):
        missing_targets = ~np.isin(a, A[(labels != v) & R])
        if missing_targets.any():
            raise ValueError(
                f'Training set for fold {v} has no complete cases with exposure '
                f'{a[missing_targets][0]!r}; use fewer folds or other fold labels.'
            )


def fit_fold_models(Y, A, L, R, C, train, fit_pi_RL, pi_estimators, link_function_suite):
    """Steps 1-2 (fit): one fold's pi models and outcome model, on its training rows."""
    s = C.shape[1] - 1
    models = {
        'pi_A': fit_pi_A(A[train], L[train], R[train], pi_estimators['pi_A']),
        'pi_RA': fit_pi_RA(~np.isnan(A[train]), L[train], C[train, s], pi_estimators['pi_RA']),
        'pi_RL': fit_pi_RL(train),
    }
    if len(models['pi_RL']) != s:
        raise ValueError(f'fit_pi_RL must return {s} stage models.')
    models['eta_1'] = fit_eta_1(Y[train], A[train], L[train], R[train], link_function_suite)
    models['eta_backward'] = {}
    return models


def predict_targeting_probabilities(models, A, L, L_O, L_M, R, C, m, a, test,
                                    pi_A, pi_RA, cumulative):
    """Fill fold v's held-out rows of the probabilities that form the
    targeting weights of steps 3 and 4(B), in place.

    The pi models are fitted in step 1 (fit_fold_models); this evaluates
    fold v's models on fold v's rows only, so every row's weight comes from
    models that did not see it.
        pi_A[:, j]        pi_A(L) = P(A = a_j | L, R = 1), on rows with R = 1 and A = a_j
        pi_RA             pi_RA(L), on rows with R = 1
        cumulative[:, k]  prod_{h <= k} pi_RLh, on rows observed through stage k-1
                          (NaN on rows that never reach it)
    Step 3 weights by 1 / (pi_A * pi_RA * cumulative[:, s]); step 4(B) for
    stage k-1 weights by 1 / cumulative[:, k].
    """
    s = C.shape[1] - 1
    rows = test & R
    if rows.any():
        pi_RA[rows] = predict_class_probability(models['pi_RA'], L[rows], True)
    for j, a_value in enumerate(a):
        rows = test & R & (A == a_value)
        if not rows.any():          # no held-out rows need this target
            continue
        pi_A[rows, j] = predict_class_probability(models['pi_A'], L[rows], a_value)
    for k in range(1, s + 1):
        rows = test & C[:, k - 1]
        if rows.any():
            cumulative[rows, k] = cumulative[rows, k - 1] * predict_class_probability(
                models['pi_RL'][k - 1], _stage_features(L_O, L_M, m[k - 1], rows), True)
        cumulative[test & ~C[:, k - 1], k] = np.nan


def predict_T_s_initial(models, L, C, a, test, T_s_initial):
    """Step 2 (predict): fill fold v's held-out rows of T_s_initial in place.

    Evaluates fold v's eta_1 at A = a_j for each target, on every held-out
    row with all confounders observed (C_s), including rows with A missing,
    because step 3 updates T_s on all of C_s.
    """
    rows = test & C[:, -1]
    if rows.any():
        T_s_initial[rows] = predict_T_1_initial(models['eta_1'], L, rows, a)[rows]


def target_T_s(Y, A, R, C, a, labels, pi_A, pi_RA, cumulative, T_s_initial, chains,
               link_function_suite, tolerance=None, residual_tolerance=1e-8):
    """Step 3: one pooled fluctuation per target for the outcome predictions.

    Fit on complete cases with A equal to the target, weighted by
    1 / (pi_A * pi_RA * prod pi_RL) from held-out predictions, then update
    every row observed through the last stage. Each fold's training chain
    gets the same fluctuation. Return fluctuations, updates and diagnostics.
    """
    s = C.shape[1] - 1
    T_s_updated = np.full_like(T_s_initial, np.nan)
    fluctuations = np.empty(len(a))
    diagnostics = []
    for j, a_value in enumerate(a):
        selected = R & (A == a_value)
        weights = _inverse_weights(pi_A[selected, j] * pi_RA[selected] * cumulative[selected, s])
        offset = link_function_suite['g'](T_s_initial[selected, j])
        fluctuations[j], diagnostic = _solve(
            link_function_suite, np.sum(weights * Y[selected]), offset, weights,
            tolerance, residual_tolerance)
        diagnostics.append(diagnostic)
        rows = C[:, s]
        T_s_updated[rows, j] = _update(link_function_suite, T_s_initial[rows, j],
                                       fluctuations[j], f'T_{s} update for exposure {a_value!r}')
        _shift_chains(chains, labels, C[:, s], s, j, fluctuations[j], link_function_suite)
    return fluctuations, T_s_updated, diagnostics


def fit_T_k_minus_1(L_O, L_M, C, m, k, labels, chains, fold_models, estimate_regression):
    """Step 4(A): each fold regresses its training chain at stage k on
    [1, L_O, L_M[:, :m[k-1]]] over its training rows observed through k.

    Return held-out initial predictions for stage k-1 (on C_(k-1)); each
    fold's chain gets its own training-row predictions, and its models are
    stored in fold_models[v]['eta_backward'][k-1].
    """
    r = k - 1
    n, J = len(labels), chains[0][k].shape[1]
    T_initial = np.full((n, J), np.nan)
    for v, chain in enumerate(chains):
        test, train = labels == v, labels != v
        fit_rows = train & C[:, k]
        if not fit_rows.any():
            raise ValueError(f'Training set for fold {v} has no rows observed through stage {k}.')
        if not np.isfinite(chain[k][fit_rows]).all():
            raise ValueError('Training pseudo-outcomes must be finite on the fitting sample.')
        test_rows, train_rows = test & C[:, r], train & C[:, r]
        X_fit, X_test, X_train = (
            np.column_stack((np.ones(rows.sum()), _stage_features(L_O, L_M, m[r], rows)))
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


def target_T_k_minus_1(T_k_updated, T_initial, C, k, labels, cumulative, chains,
                       link_function_suite, tolerance=None, residual_tolerance=1e-8):
    """Step 4(B): one pooled fluctuation per target for stage k-1.

    Fit on C_k with updated T_k as the response and 1 / prod_(h<=k) pi_RLh
    (held out) as the weight; update on C_(k-1). Each fold's training chain
    gets the same fluctuation. Return fluctuations, updates and diagnostics.
    """
    r = k - 1
    selected = C[:, k]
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
        rows = C[:, r]
        T_updated[rows, j] = _update(link_function_suite, T_initial[rows, j],
                                     fluctuations[j], f'T_{r} update for target column {j}')
        _shift_chains(chains, labels, C[:, r], r, j, fluctuations[j], link_function_suite)
    return fluctuations, T_updated, diagnostics


def cross_fit_missing_data_tmle(Y, A, L_O, L_M, a, C, m, labels, fit_pi_RL, pi_estimators,
                                link_function_suite, backward_regressions,
                                tolerance=None, residual_tolerance=1e-8):
    """Run cross-fitted TMLE-A or TMLE-B (missing exposure and confounders)
    on validated inputs; see the module docstring.

    fit_pi_RL(train_mask) returns the s fitted stage models for one training
    set. backward_regressions holds s resolved (X, y) fitting functions;
    entry r estimates stage r. Returns a dictionary of held-out arrays,
    pooled fluctuations, per-fold models and diagnostics.
    """
    n, J, s = len(Y), len(a), C.shape[1] - 1
    check_stage_layout(L_M, C, m, backward_regressions)
    L = np.column_stack((L_O, L_M))
    R = ~np.isnan(A) & C[:, s]
    check_training_targets(A, a, R, labels)

    # Steps 1-2 per fold: fit the pi models and eta_1 on the training rows; on the
    # held-out rows, evaluate the targeting probabilities and the step 2 predictions.
    pi_A = np.full((n, J), np.nan)          # P(A = a_j | L, R = 1), on R rows
    pi_RA = np.full(n, np.nan)              # P(R_A = 1 | L, C_s), on R rows
    cumulative = np.ones((n, s + 1))        # prod_{h <= k} pi_RLh, on C_k rows
    T_initial = {s: np.full((n, J), np.nan)}
    chains = []                             # each fold's training-row chain
    fold_models = []
    for v in range(labels.max() + 1):
        test, train = labels == v, labels != v
        try:
            models = fit_fold_models(Y, A, L, R, C, train, fit_pi_RL, pi_estimators,
                                     link_function_suite)
        except Exception as error:
            add_note(error, f'In the training set for fold {v} ({train.sum()} rows).')
            raise
        fold_models.append(models)
        predict_targeting_probabilities(models, A, L, L_O, L_M, R, C, m, a, test,
                                        pi_A, pi_RA, cumulative)
        predict_T_s_initial(models, L, C, a, test, T_initial[s])
        chains.append({s: predict_T_1_initial(models['eta_1'], L, train & C[:, s], a)})

    # Step 3: pooled fluctuation of the outcome predictions.
    T_updated, fluctuations, diagnostics = {}, {}, {}
    fluctuations[s], T_updated[s], diagnostics[s] = target_T_s(
        Y, A, R, C, a, labels, pi_A, pi_RA, cumulative, T_initial[s], chains,
        link_function_suite, tolerance, residual_tolerance)

    # Step 4: backward recursion; (A) per-fold regressions, (B) pooled fluctuation.
    for k in range(s, 0, -1):
        T_initial[k - 1] = fit_T_k_minus_1(L_O, L_M, C, m, k, labels, chains, fold_models,
                                           backward_regressions[k - 1])
        fluctuations[k - 1], T_updated[k - 1], diagnostics[k - 1] = target_T_k_minus_1(
            T_updated[k], T_initial[k - 1], C, k, labels, cumulative, chains,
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
        'R': R,
    }
