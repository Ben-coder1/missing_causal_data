"""TMLE-A, TMLE-B and their cross-fitted versions against an independent reference.

The reference below re-implements Algorithms 1 and 2 of Wen and McGee
directly from the paper (and the pooled CV-TMLE extension), using only
scikit-learn, statsmodels and scipy. It shares no code with the package.
Every pi model is refitted from its defining rows and labels, every
targeting step is solved from its estimating equation, and the influence
function is computed row by row from equations (3) and (5). The package
must reproduce every intermediate quantity, not only the final estimate.

Observation masks: C_0 is everyone, C_k means L_M1, ..., L_Mk are observed
(TMLE-B), and TMLE-A has the single stage C_1 = R_L = all of L_M observed.
Complete cases are R = R_A & C_s.
"""

import sys
import unittest
import warnings
from pathlib import Path

import numpy as np
import statsmodels.api as sm
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC))
from missing_tmle import TMLEA, TMLEB, CVTMLEA, CVTMLEB  # noqa: E402

TARGETS = np.array([1, 0])    # not sorted, so a label used as a column index fails


def make_data(n=1500, seed=0, exposure_missing_only_without_L=False):
    """Two partially observed confounders with the paper's kinds of mechanisms.

    R_A depends on the exposure itself (allowed under I_A and I_B), and
    observing L_M2 depends on the earlier partially observed L_M1. Some
    rows are missing only L_M2, and some have L_M2 but not L_M1.
    """
    rng = np.random.default_rng(seed)
    L_O = rng.normal(size=(n, 2))
    L_M1 = .5 * L_O[:, 0] + rng.normal(size=n)
    L_M2 = .4 * L_M1 - .3 * L_O[:, 1] + rng.normal(size=n)
    A = rng.binomial(1, expit(.3 * L_O[:, 0] - .4 * L_M1 + .3 * L_M2)).astype(float)
    Y = rng.binomial(1, expit(-.4 + .8 * A + .5 * L_O[:, 1] + .4 * L_M1 - .3 * L_M2)).astype(float)
    observed_1 = rng.random(n) < expit(1.2 + .5 * L_O[:, 0])
    observed_2 = rng.random(n) < expit(1.0 - .6 * L_M1 + .3 * L_O[:, 1])
    L_M = np.column_stack((np.where(observed_1, L_M1, np.nan), np.where(observed_2, L_M2, np.nan)))
    if exposure_missing_only_without_L:
        exposure_observed = ~np.isnan(L_M).any(axis=1) | (rng.random(n) < .5)
    else:
        exposure_observed = rng.random(n) < expit(1.3 - .8 * A + .3 * L_O[:, 1])
    A = np.where(exposure_observed, A, np.nan)
    return Y, A, L_O, L_M


def fit_probability(X, y):
    """Unpenalized logistic regression of a 0/1 label; None if always 1."""
    if y.all():
        return None
    return LogisticRegression(C=np.inf, solver='lbfgs', max_iter=2000).fit(X, y)


def probability(model, X, label=1):
    """P(label | X), selecting the column by the model's own classes_."""
    if model is None or len(X) == 0:
        return np.ones(len(X))
    return model.predict_proba(X)[:, list(model.classes_).index(label)]


def fit_mean(X, y):
    """Binomial GLM for a binary or fractional response."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return sm.GLM(y, X, family=sm.families.Binomial()).fit()


def solve_fluctuation(response, initial, weight):
    """Solve sum w * (response - expit(logit(initial) + e)) = 0 for e."""
    def score(e):
        return np.sum(weight * (response - expit(logit(initial) + e)))
    return brentq(score, -30, 30, xtol=1e-13)


def reference_tmle(Y, A, L_O, L_M, a, variant, labels=None):
    """Algorithm 1 (variant 'A') or 2 ('B'); cross-fitted when labels is given.

    Without labels every model is fitted and evaluated on all rows. With
    labels, fold v's models are fitted on rows with labels != v and used
    on rows with labels == v; fold v's backward regressions are fitted to
    fold v's own predictions on its training rows, shifted by the pooled
    fluctuations; each fluctuation is solved once over all rows.
    """
    n, q = L_M.shape
    L = np.column_stack((L_O, L_M))
    observed = ~np.isnan(L_M)
    if variant == 'A':
        C = np.column_stack((np.ones(n, bool), observed.all(axis=1)))
        columns = [0, q]          # L_M columns usable at each stage
    else:
        C = np.column_stack([np.ones(n, bool)] + [observed[:, :k].all(axis=1) for k in range(1, q + 1)])
        columns = list(range(q + 1))
    s = C.shape[1] - 1
    R_A = ~np.isnan(A)
    R = R_A & C[:, s]
    folds = [(np.ones(n, bool), np.ones(n, bool))] if labels is None else \
        [(labels != v, labels == v) for v in np.unique(labels)]

    def stage_X(rows, k):
        return np.column_stack((L_O[rows], L_M[rows, :columns[k]]))

    J = len(a)
    pi_A, pi_RA = np.full((n, J), np.nan), np.full(n, np.nan)
    cumulative = np.full((n, s + 1), np.nan)
    cumulative[:, 0] = 1
    T_initial = {s: np.full((n, J), np.nan)}
    chains, fold_models = [], []
    for train, test in folds:
        models = {'pi_A': LogisticRegression(C=np.inf, solver='lbfgs', max_iter=2000)
                  .fit(L[train & R], A[train & R]),
                  'pi_RA': fit_probability(L[train & C[:, s]], R_A[train & C[:, s]]),
                  'pi_RL': [fit_probability(stage_X(train & C[:, k - 1], k - 1),
                                            C[train & C[:, k - 1], k]) for k in range(1, s + 1)]}
        X_outcome = np.column_stack((np.ones(n), A, L))
        models['eta_1'] = fit_mean(X_outcome[train & R], Y[train & R])
        fold_models.append(models)
        for j, value in enumerate(a):
            rows = test & R & (A == value)
            pi_A[rows, j] = probability(models['pi_A'], L[rows], value)
        pi_RA[test & R] = probability(models['pi_RA'], L[test & R])
        for k in range(1, s + 1):
            rows = test & C[:, k - 1]
            cumulative[rows, k] = cumulative[rows, k - 1] * probability(models['pi_RL'][k - 1], stage_X(rows, k - 1))
        chain = {s: np.full((n, J), np.nan)}
        for j, value in enumerate(a):
            X_a = np.column_stack((np.ones(n), np.full(n, value), L))
            T_initial[s][test & C[:, s], j] = models['eta_1'].predict(X_a[test & C[:, s]])
            chain[s][train & C[:, s], j] = models['eta_1'].predict(X_a[train & C[:, s]])
        chains.append(chain)

    T_updated, fluctuations = {}, {}

    def shift(stage, j, e):
        for (train, _), chain in zip(folds, chains):
            rows = train & C[:, stage]
            chain[stage][rows, j] = expit(logit(chain[stage][rows, j]) + e)

    # Step 3: weight 1 / (pi_A pi_RA prod pi_RL) on R & (A == a); update C_s.
    T_updated[s], fluctuations[s] = np.full((n, J), np.nan), np.empty(J)
    for j, value in enumerate(a):
        rows = R & (A == value)
        weight = 1 / (pi_A[rows, j] * pi_RA[rows] * cumulative[rows, s])
        fluctuations[s][j] = solve_fluctuation(Y[rows], T_initial[s][rows, j], weight)
        T_updated[s][C[:, s], j] = expit(logit(T_initial[s][C[:, s], j]) + fluctuations[s][j])
        shift(s, j, fluctuations[s][j])

    # Step 4: (A) regress T*_k on [1, L_O, L_M[:, :columns[k-1]]] over C_k;
    # (B) weight 1 / prod_{h<=k} pi_RLh on C_k; update C_(k-1).
    for k in range(s, 0, -1):
        T_initial[k - 1] = np.full((n, J), np.nan)
        for (train, test), chain, models in zip(folds, chains, fold_models):
            chain[k - 1] = np.full((n, J), np.nan)
            fit_rows = train & C[:, k]
            backward = []
            for j in range(J):
                # Response: T*_k, the just-updated predictions (Algorithm 1
                # step 4 says so explicitly; Algorithm 2 step 4(A) omits the
                # star, and the updated reading is the coherent one).
                X_fit = np.column_stack((np.ones(fit_rows.sum()), stage_X(fit_rows, k - 1)))
                model = fit_mean(X_fit, chain[k][fit_rows, j])
                backward.append(model)
                for rows, target in ((test & C[:, k - 1], T_initial[k - 1]),
                                     (train & C[:, k - 1], chain[k - 1])):
                    target[rows, j] = model.predict(np.column_stack((np.ones(rows.sum()), stage_X(rows, k - 1))))
            models.setdefault('backward', {})[k - 1] = backward
        rows = C[:, k]
        weight = 1 / cumulative[rows, k]
        T_updated[k - 1], fluctuations[k - 1] = np.full((n, J), np.nan), np.empty(J)
        for j in range(J):
            fluctuations[k - 1][j] = solve_fluctuation(T_updated[k][rows, j], T_initial[k - 1][rows, j], weight)
            update = C[:, k - 1]
            T_updated[k - 1][update, j] = expit(logit(T_initial[k - 1][update, j]) + fluctuations[k - 1][j])
            shift(k - 1, j, fluctuations[k - 1][j])

    estimates = T_updated[0].mean(axis=0)
    # Equations (3) and (5), row by row: each term is added where its indicator is 1.
    influence = T_updated[0] - estimates
    for k in range(1, s + 1):
        rows = C[:, k]
        influence[rows] += (T_updated[k][rows] - T_updated[k - 1][rows]) / cumulative[rows, k, None]
    for j, value in enumerate(a):
        rows = R & (A == value)
        influence[rows, j] += (Y[rows] - T_updated[s][rows, j]) / (pi_A[rows, j] * pi_RA[rows] * cumulative[rows, s])
    return {'estimates': estimates, 'influence': influence, 'T_initial': T_initial,
            'T_updated': T_updated, 'fluctuations': fluctuations, 'models': fold_models,
            'pi_A': pi_A, 'pi_RA': pi_RA, 'cumulative': cumulative, 's': s, 'C': C,
            'columns': columns}


def package_stages(result, variant):
    """Map a package result onto the reference's stage-indexed dictionaries."""
    if variant == 'A':
        return ({1: result['T_1_initial'], 0: result['T_0_initial']},
                {1: result['T_1_updated'], 0: result['T_0_updated']},
                {1: result['epsilon_1'], 0: result['epsilon_0']})
    q = max(result['T_updated'])
    fluctuations = {q: result['epsilon_q'], **result['nu_backward']}
    return result['T_initial'], result['T_updated'], fluctuations


class ReferenceImplementationTests(unittest.TestCase):
    TOLERANCE = dict(rtol=1e-6, atol=1e-8)

    def assert_matches_reference(self, result, reference, variant, cross_fitted):
        close = lambda x, y: np.testing.assert_allclose(x, y, **self.TOLERANCE)  # noqa: E731
        T_initial, T_updated, fluctuations = package_stages(result, variant)
        C, s = reference['C'], reference['s']
        self.assertEqual(sorted(T_initial), list(range(s + 1)))
        for stage in range(s + 1):
            with self.subTest(stage=stage):
                # Documented masks for the initial predictions: the CV
                # versions fill all of C_stage; TMLEA/TMLEB fill a backward
                # stage only on its fitting rows C_(stage+1). Arrays are
                # compared whole, so NaN patterns are checked too.
                expected = reference['T_initial'][stage].copy()
                if not cross_fitted and stage < s:
                    expected[~C[:, stage + 1]] = np.nan
                close(T_initial[stage], expected)
                close(T_updated[stage], reference['T_updated'][stage])
                close(fluctuations[stage], reference['fluctuations'][stage])
        # SE with ddof=1: the package's finite-sample convention (the paper
        # states the variance as the second moment of the influence function).
        close(result['estimates'], reference['estimates'])
        close(result['influence'], reference['influence'])
        close(result['se'], reference['influence'].std(axis=0, ddof=1) / np.sqrt(len(reference['influence'])))

    def assert_same_models(self, package_models, eta_1, backward, reference_models, reference,
                           A, L_O, L_M):
        """Compare every fitted model on every row (missing entries set to 0),
        so each model's fitting rows, labels and responses must match."""
        close = lambda x, y: np.testing.assert_allclose(x, y, **self.TOLERANCE)  # noqa: E731
        n = len(L_O)
        complete_L = np.nan_to_num(np.column_stack((L_O, L_M)))
        for value in TARGETS:
            close(probability(package_models['pi_A'], complete_L, value),
                  probability(reference_models['pi_A'], complete_L, value))
        close(probability(package_models['pi_RA'], complete_L, True),
              probability(reference_models['pi_RA'], complete_L))
        package_pi_RL = package_models['pi_RL']
        if not isinstance(package_pi_RL, list):          # TMLEA and CVTMLEA return one model
            package_pi_RL = [package_pi_RL]
        self.assertEqual(len(package_pi_RL), reference['s'])
        for k, (fitted, expected) in enumerate(zip(package_pi_RL, reference_models['pi_RL'])):
            X = np.column_stack((L_O, np.nan_to_num(L_M[:, :reference['columns'][k]])))
            close(probability(fitted, X, True), probability(expected, X))
        X_outcome = np.column_stack((np.ones(n), np.nan_to_num(A), complete_L))
        close(eta_1.predict(X_outcome), reference_models['eta_1'].predict(X_outcome))
        self.assertEqual(sorted(backward), list(range(reference['s'])))
        for r, models in backward.items():
            X = np.column_stack((np.ones(n), L_O, np.nan_to_num(L_M[:, :reference['columns'][r]])))
            self.assertEqual(len(models), len(TARGETS))
            for fitted, expected in zip(models, reference_models['backward'][r]):
                close(fitted.predict(X), expected.predict(X))

    def run_case(self, variant, cross_fitted, data, labels=None):
        Y, A, L_O, L_M = data
        if cross_fitted and labels is None:
            labels = np.arange(len(Y)) % 3
        if cross_fitted:
            estimator = CVTMLEA if variant == 'A' else CVTMLEB
            result = estimator(Y, A, L_O, L_M, TARGETS, folds=labels, return_intermediates=True)
            np.testing.assert_array_equal(result['folds'], labels)
        else:
            estimator = TMLEA if variant == 'A' else TMLEB
            result = estimator(Y, A, L_O, L_M, TARGETS, return_intermediates=True)
        reference = reference_tmle(Y, A, L_O, L_M, TARGETS, variant, labels)
        self.assert_matches_reference(result, reference, variant, cross_fitted)
        K = len(reference['models'])
        as_list = (lambda x: x) if cross_fitted else (lambda x: [x])  # noqa: E731
        package_models, eta_1 = as_list(result['models']), as_list(result['eta_1'])
        if variant == 'A':
            backward = [{0: models} for models in as_list(result['eta_0'])]
        else:
            stages = result['eta_backward']
            backward = [{r: as_list(stages[r])[v] for r in stages} for v in range(K)]
        self.assertEqual([len(package_models), len(eta_1), len(backward)], [K] * 3)
        for v in range(K):
            with self.subTest(fold=v):
                # Fold v's models must be the ones fitted without fold v.
                self.assert_same_models(package_models[v], eta_1[v], backward[v],
                                        reference['models'][v], reference, A, L_O, L_M)
        return result, reference

    def test_tmle_a_matches_algorithm_1_and_equation_3(self):
        self.run_case('A', False, make_data(seed=1))

    def test_tmle_b_matches_algorithm_2_and_equation_5(self):
        self.run_case('B', False, make_data(seed=2))

    def test_cv_tmle_a_matches_the_cross_fitted_reference(self):
        self.run_case('A', True, make_data(seed=3))

    def test_cv_tmle_b_matches_the_cross_fitted_reference(self):
        self.run_case('B', True, make_data(seed=4))

    def test_pi_RA_is_one_when_exposure_is_missing_only_outside_the_complete_confounder_rows(self):
        data = make_data(seed=5, exposure_missing_only_without_L=True)
        Y, A, L_O, L_M = data
        self.assertTrue(np.isnan(A).any())
        for variant in ('A', 'B'):
            with self.subTest(variant=variant):
                result, reference = self.run_case(variant, False, data)
                self.assertIsNone(reference['models'][0]['pi_RA'])
                L = np.nan_to_num(np.column_stack((L_O, L_M)))
                np.testing.assert_array_equal(result['models']['pi_RA'].predict_proba(L)[:, -1], 1)

    def test_cv_pi_RA_is_decided_per_training_set_and_a_fold_can_lack_a_target(self):
        # Every complete-confounder row with missing exposure is put in fold 0,
        # so fold 0's training set has pi_RA = 1 while the others fit it.
        # Fold 2 has no complete cases with A = 1 among its held-out rows.
        Y, A, L_O, L_M = make_data(seed=6)
        R_L = ~np.isnan(L_M).any(axis=1)
        labels = np.arange(len(Y)) % 3
        labels[R_L & np.isnan(A)] = 0
        moved = (labels == 2) & R_L & (A == 1)
        labels[moved] = 1
        self.assertTrue(((labels == 0) & R_L & np.isnan(A)).any())
        self.assertFalse(((labels == 2) & R_L & (A == 1)).any())
        for variant in ('A', 'B'):
            with self.subTest(variant=variant):
                result, reference = self.run_case(variant, True, (Y, A, L_O, L_M), labels)
                self.assertIsNone(reference['models'][0]['pi_RA'])
                self.assertIsNotNone(reference['models'][1]['pi_RA'])
                L = np.nan_to_num(np.column_stack((L_O, L_M)))
                np.testing.assert_array_equal(probability(result['models'][0]['pi_RA'], L, True), 1)

    def test_fixture_has_every_observation_pattern(self):
        Y, A, L_O, L_M = make_data(seed=1)
        observed = ~np.isnan(L_M)
        patterns = {(bool(a), bool(l1), bool(l2)) for a, l1, l2 in
                    zip(~np.isnan(A), observed[:, 0], observed[:, 1])}
        self.assertEqual(len(patterns), 8)


if __name__ == '__main__':
    unittest.main()
