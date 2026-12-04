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

from probability_helpers import fit_pi_A, fit_pi_RA, predict_class_probability
from outcome_helpers import fit_eta_1, predict_T_1_initial
from link_function_suites import check_epsilon_solution, warn_inverse_link_boundaries


def make_folds(n, folds=5, strata=None, random_state=None):
    """Return integer fold labels 0, ..., K-1 of shape (n,).

    folds is the number of folds K (at least 2) or an array of n fold labels
    of any type, which is relabelled to 0, ..., K-1 in sorted order. With an
    integer, rows are shuffled within each stratum (rows sharing a value of
    strata, an (n,) or (n, d) array) and dealt round-robin, so every fold
    gets a near-equal share of each stratum.
    """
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


def cross_fit_tmle(Y, A, L_O, L_M, a, C, m, labels, fit_pi_RL, pi_estimators,
                   link_function_suite, backward_regressions,
                   tolerance=None, residual_tolerance=1e-8):
    """Run the cross-fitted TMLE on validated inputs; see the module docstring.

    fit_pi_RL(train_mask) returns the s fitted stage models for one training
    set. backward_regressions holds s resolved (X, y) fitting functions;
    entry r estimates stage r. Returns a dictionary of held-out arrays,
    pooled fluctuations, per-fold models and diagnostics.
    """
    n, J, s = len(Y), len(a), C.shape[1] - 1
    K = labels.max() + 1
    if len(m) != s + 1 or len(backward_regressions) != s:
        raise ValueError(f'With {s} stages, m needs {s + 1} entries and backward_regressions {s}.')
    if any(later < earlier for earlier, later in zip(m, m[1:])) or not 0 <= m[0] <= m[-1] <= L_M.shape[1]:
        raise ValueError('m must be nondecreasing and between 0 and the number of L_M columns.')
    if any(np.isnan(L_M[C[:, k], :m[k]]).any() for k in range(s + 1)):
        raise ValueError('m uses L_M columns that are missing for rows observed through that stage.')
    L = np.column_stack((L_O, L_M))
    R = ~np.isnan(A) & C[:, s]

    # Steps 1-2: per-fold nuisances; held-out probabilities and predictions.
    pi_A = np.full((n, J), np.nan)          # P(A = a_j | L, R = 1), on R rows
    pi_RA = np.full(n, np.nan)              # P(R_A = 1 | L, C_s), on R rows
    cumulative = np.ones((n, s + 1))        # prod_{h <= k} pi_RLh, on C_k rows
    T_initial = {s: np.full((n, J), np.nan)}
    chains = []                             # each fold's training-row chain
    fold_models = []
    for v in range(K):
        missing_targets = ~np.isin(a, A[(labels != v) & R])
        if missing_targets.any():
            raise ValueError(
                f'Training set for fold {v} has no complete cases with exposure '
                f'{a[missing_targets][0]!r}; use fewer folds or other fold labels.'
            )
    for v in range(K):
        test, train = labels == v, labels != v
        models = {
            'pi_A': fit_pi_A(A[train], L[train], R[train], pi_estimators['pi_A']),
            'pi_RA': fit_pi_RA(~np.isnan(A[train]), L[train], C[train, s],
                               pi_estimators['pi_RA']),
            'pi_RL': fit_pi_RL(train),
        }
        if len(models['pi_RL']) != s:
            raise ValueError(f'fit_pi_RL must return {s} stage models.')
        eta_1 = fit_eta_1(Y[train], A[train], L[train], R[train], link_function_suite)
        fold_models.append({**models, 'eta_1': eta_1, 'eta_backward': {}})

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

        rows = test & C[:, s]
        if rows.any():
            T_initial[s][rows] = predict_T_1_initial(eta_1, L, rows, a)[rows]
        chains.append({s: predict_T_1_initial(eta_1, L, train & C[:, s], a)})

    # Step 3: pooled fluctuation of the outcome predictions.
    T_updated = {s: np.full((n, J), np.nan)}
    fluctuations = {s: np.empty(J)}
    diagnostics = {s: []}
    for j, a_value in enumerate(a):
        selected = R & (A == a_value)
        denominator = pi_A[selected, j] * pi_RA[selected] * cumulative[selected, s]
        if np.any(denominator == 0):
            raise ValueError('Targeting probability product underflowed to zero.')
        with np.errstate(over='ignore'):
            weights = 1 / denominator
        if not np.isfinite(weights).all():
            raise ValueError('Targeting weights must be finite; inverse probabilities overflowed.')
        offset = link_function_suite['g'](T_initial[s][selected, j])
        fluctuations[s][j], diagnostic = _solve(
            link_function_suite, np.sum(weights * Y[selected]), offset, weights,
            tolerance, residual_tolerance)
        diagnostics[s].append(diagnostic)
        rows = C[:, s]
        T_updated[s][rows, j] = _update(link_function_suite, T_initial[s][rows, j],
                                        fluctuations[s][j], f'T_{s} update for exposure {a_value!r}')
        for v, chain in enumerate(chains):
            rows = (labels != v) & C[:, s]
            chain[s][rows, j] = link_function_suite['g_inverse'](
                link_function_suite['g'](chain[s][rows, j]) + fluctuations[s][j])

    # Step 4: backward recursion; folds inside, pooled fluctuation per stage.
    for k in range(s, 0, -1):
        r = k - 1
        T_initial[r] = np.full((n, J), np.nan)
        for v, chain in enumerate(chains):
            test, train = labels == v, labels != v
            fit_rows = train & C[:, k]
            if not fit_rows.any():
                raise ValueError(f'Training set for fold {v} has no rows observed through stage {k}.')
            if not np.isfinite(chain[k][fit_rows]).all():
                raise ValueError('Training pseudo-outcomes must be finite on the fitting sample.')
            X_fit = np.column_stack((np.ones(fit_rows.sum()),
                                     _stage_features(L_O, L_M, m[r], fit_rows)))
            test_rows, train_rows = test & C[:, r], train & C[:, r]
            X_test = np.column_stack((np.ones(test_rows.sum()),
                                      _stage_features(L_O, L_M, m[r], test_rows)))
            X_train = np.column_stack((np.ones(train_rows.sum()),
                                       _stage_features(L_O, L_M, m[r], train_rows)))
            chain[r] = np.full((n, J), np.nan)
            stage_models = []
            for j in range(J):
                model = backward_regressions[r](X_fit, chain[k][fit_rows, j])
                stage_models.append(model)
                if test_rows.any():
                    T_initial[r][test_rows, j] = model.predict(X_test)
                chain[r][train_rows, j] = model.predict(X_train)
            fold_models[v]['eta_backward'][r] = stage_models

        selected = C[:, k]
        denominator = cumulative[selected, k]
        if np.any(denominator == 0):
            raise ValueError('Targeting probability product underflowed to zero.')
        with np.errstate(over='ignore'):
            weights = 1 / denominator
        if not np.isfinite(weights).all():
            raise ValueError('Targeting weights must be finite; inverse probabilities overflowed.')
        if not np.isfinite(T_updated[k][selected]).all():
            raise ValueError('Updated pseudo-outcomes must be finite on the fitting sample.')
        T_updated[r] = np.full((n, J), np.nan)
        fluctuations[r] = np.empty(J)
        diagnostics[r] = []
        for j in range(J):
            offset = link_function_suite['g'](T_initial[r][selected, j])
            if not np.isfinite(offset).all():
                raise ValueError('Initial predictions must have finite link values; no clipping is applied.')
            fluctuations[r][j], diagnostic = _solve(
                link_function_suite, np.sum(weights * T_updated[k][selected, j]),
                offset, weights, tolerance, residual_tolerance)
            diagnostics[r].append(diagnostic)
            rows = C[:, r]
            T_updated[r][rows, j] = _update(link_function_suite, T_initial[r][rows, j],
                                            fluctuations[r][j], f'T_{r} update for target column {j}')
            for v, chain in enumerate(chains):
                rows = (labels != v) & C[:, r]
                chain[r][rows, j] = link_function_suite['g_inverse'](
                    link_function_suite['g'](chain[r][rows, j]) + fluctuations[r][j])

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
