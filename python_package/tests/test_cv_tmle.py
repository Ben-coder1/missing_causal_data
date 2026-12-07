"""Checks for the cross-fitted TMLEs (CVTMLEA, CVTMLEB).

Set RUN_SLOW=1 to also run the Monte Carlo coverage check with random
forests for every nuisance function.
"""

import os
from pathlib import Path
import sys
import unittest
import warnings

import numpy as np
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression

SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC))
from missing_tmle.cross_fitting import make_folds  # noqa: E402
from missing_tmle.link_function_suites import LOGISTIC_LINK_FUNCTION_SUITE, estimate_logistic_regression  # noqa: E402

from missing_tmle.tmle_a import TMLEA  # noqa: E402
from missing_tmle.tmle_b import TMLEB  # noqa: E402
from missing_tmle.cv_tmle_a import CVTMLEA  # noqa: E402
from missing_tmle import cv_tmle_b as CVTMLEB_MODULE  # noqa: E402
CVTMLEB = CVTMLEB_MODULE.CVTMLEB
from missing_tmle.tmle_b import fit_pi_RL as FIT_PI_RL_B  # noqa: E402

warnings.filterwarnings('ignore', category=FutureWarning)


def simulate(n, seed, q=2, joint=False):
    """Binary A and Y, continuous L_O, q continuous L_M, MAR-style missingness."""
    rng = np.random.default_rng(seed)
    L_O = rng.normal(size=(n, 2))
    L_M = rng.normal(size=(n, q)) + .5 * L_O[:, :1]
    A = rng.binomial(1, expit(-.2 + .5 * L_O[:, 0] - .4 * L_M[:, 0])).astype(float)
    Y = rng.binomial(1, expit(-.5 + A + .4 * L_O[:, 1] + .5 * L_M.sum(axis=1))).astype(float)
    if joint:
        observed = rng.random(n) < expit(1.5 + .5 * L_O[:, 0])
        L_M[~observed] = np.nan
    else:
        for k in range(q):
            observed = rng.random(n) < expit(1.5 + .5 * L_O[:, 0] - .2 * k)
            L_M[~observed, k] = np.nan
    R_A = rng.random(n) < expit(1.5 + .3 * L_O[:, 0])
    A[~R_A] = np.nan
    return Y, A, L_O, L_M


def truth(a_value, q=2, n=2_000_000, seed=99):
    rng = np.random.default_rng(seed)
    L_O = rng.normal(size=(n, 2))
    L_M = rng.normal(size=(n, q)) + .5 * L_O[:, :1]
    return expit(-.5 + a_value + .4 * L_O[:, 1] + .5 * L_M.sum(axis=1)).mean()


# Row ids: L_O[:, 0] is continuous, so its values identify rows.
FIT_LOG = []


class RecordingClassifier:
    """Logistic regression that records the rows (by L_O[:, 0]) it was fitted on."""

    def __init__(self, id_column=0):
        self.id_column = id_column

    def fit(self, X, y):
        FIT_LOG.append(set(np.round(X[:, self.id_column], 12)))
        self.model_ = LogisticRegression(C=np.inf, max_iter=2000).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


class RecordingRegression:
    """Logistic GLM for fractional responses that records its fitting rows."""

    def __init__(self, id_column):
        self.id_column = id_column

    def fit(self, X, y):
        FIT_LOG.append(set(np.round(X[:, self.id_column], 12)))
        self.model_ = estimate_logistic_regression(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


class Bounded:
    """Bound a forest's probabilities or means to [b, 1 - b] (tests only)."""

    def __init__(self, base, bound=1e-3):
        self.base, self.bound = base, bound

    def fit(self, X, y):
        from sklearn.base import clone
        self.model_ = clone(self.base).fit(X, y)
        if hasattr(self.model_, 'classes_'):
            self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        p = np.clip(self.model_.predict_proba(X)[:, 1], self.bound, 1 - self.bound)
        return np.column_stack((1 - p, p))

    def predict(self, X):
        return np.clip(self.model_.predict(X), self.bound, 1 - self.bound)


class CrossFittedTMLETests(unittest.TestCase):
    def test_no_nuisance_sees_its_own_fold(self):
        for fit, joint in ((CVTMLEA, True), (CVTMLEB, False)):
            Y, A, L_O, L_M = simulate(600, 1, joint=joint)
            labels = make_folds(len(Y), 3, random_state=0)
            ids = np.round(L_O[:, 0], 12)
            suite = dict(LOGISTIC_LINK_FUNCTION_SUITE,
                         estimate_eta_1=RecordingRegression(id_column=2),
                         estimate_eta_0=RecordingRegression(id_column=1))
            FIT_LOG.clear()
            out = fit(Y, A, L_O, L_M, np.array([1, 0]), folds=labels,
                      estimators={key: RecordingClassifier() for key in ('pi_A', 'pi_RA', 'pi_RL')},
                      link_function_suite=suite, return_intermediates=True)
            np.testing.assert_array_equal(out['folds'], labels)
            self.assertGreater(len(FIT_LOG), 3 * 4)
            for seen in FIT_LOG:
                # Every fit uses rows from exactly one training set.
                folds_seen = {labels[ids == value][0] for value in seen}
                self.assertEqual(len(folds_seen), 2)

    def test_pooled_targeting_equations_hold(self):
        for fit, joint in ((CVTMLEA, True), (CVTMLEA, False), (CVTMLEB, False)):
            Y, A, L_O, L_M = simulate(1500, 2, joint=joint)
            out = fit(Y, A, L_O, L_M, np.array([1, 0]), random_state=1,
                      return_intermediates=True)
            self.assertEqual(out['influence'].shape, (1500, 2))
            np.testing.assert_allclose(out['influence'].mean(axis=0), 0, atol=1e-7)
            for stage in out['targeting_diagnostics'].values():
                stages = stage.values() if isinstance(stage, dict) else [stage]
                for diagnostics in stages:
                    for diagnostic in diagnostics:
                        self.assertLess(diagnostic['weighted_mean_error'], 1e-8)
            np.testing.assert_allclose(out['T_0_updated'].mean(axis=0), out['estimates'])
            self.assertTrue(np.isfinite(out['T_0_updated']).all())

    def test_a_and_b_agree_with_one_partially_observed_confounder(self):
        Y, A, L_O, L_M = simulate(1200, 3, q=1)
        a = np.array([1, 0])
        left = CVTMLEA(Y, A, L_O, L_M, a, folds=4, random_state=5, return_inference=True)
        right = CVTMLEB(Y, A, L_O, L_M, a, folds=4, random_state=5, return_inference=True)
        np.testing.assert_allclose(left['estimates'], right['estimates'], rtol=1e-10)
        np.testing.assert_allclose(left['se'], right['se'], rtol=1e-10)

    def test_close_to_full_sample_tmle_with_parametric_models(self):
        for cv, full, joint in ((CVTMLEA, TMLEA, True), (CVTMLEB, TMLEB, False)):
            Y, A, L_O, L_M = simulate(4000, 4, joint=joint)
            a = np.array([1, 0])
            cross = cv(Y, A, L_O, L_M, a, random_state=0, return_inference=True)
            plain = full(Y, A, L_O, L_M, a, return_inference=True)
            np.testing.assert_allclose(cross['estimates'], plain['estimates'], atol=.01)
            np.testing.assert_allclose(cross['se'], plain['se'], rtol=.1)

    def test_default_return_and_reproducible_folds(self):
        Y, A, L_O, L_M = simulate(800, 6)
        first = CVTMLEB(Y, A, L_O, L_M, [1], random_state=2)
        second = CVTMLEB(Y, A, L_O, L_M, [1], random_state=2)
        self.assertEqual(first.shape, (1,))
        np.testing.assert_array_equal(first, second)

    def test_fold_without_a_target_raises(self):
        Y, A, L_O, L_M = simulate(400, 7, joint=True)
        complete = ~np.isnan(A) & ~np.isnan(L_M).any(axis=1)
        labels = np.zeros(len(Y), dtype=int)
        labels[complete & (A == 1)] = 1        # fold 1's training set has no A == 1
        with self.assertRaisesRegex(ValueError, 'fold 1'):
            CVTMLEA(Y, A, L_O, L_M, [1], folds=labels)

    def test_make_folds_balances_strata(self):
        strata = np.repeat([0, 1, 2], [50, 31, 19])
        labels = make_folds(100, 5, strata, random_state=0)
        for group in range(3):
            counts = np.bincount(labels[strata == group], minlength=5)
            self.assertLessEqual(counts.max() - counts.min(), 1)
        np.testing.assert_array_equal(make_folds(4, ['b', 'a', 'b', 'c']), [1, 0, 1, 2])
        with self.assertRaises(ValueError):
            make_folds(10, 1)

    def test_changing_a_fold_does_not_change_its_own_models(self):
        # Change Y in fold 0 only. Fold 0's eta_1 must not move; fold 1's must.
        Y, A, L_O, L_M = simulate(900, 8)
        labels = make_folds(len(Y), 3, random_state=0)
        changed = np.where(labels == 0, 1 - Y, Y)
        first, second = (CVTMLEB(y, A, L_O, L_M, [1], folds=labels, return_intermediates=True)
                         for y in (Y, changed))
        held_out = (labels == 0) & ~np.isnan(L_M).any(axis=1)
        np.testing.assert_array_equal(first['T_q_initial'][held_out], second['T_q_initial'][held_out])
        other = (labels == 1) & ~np.isnan(L_M).any(axis=1)
        self.assertGreater(np.abs(first['T_q_initial'][other] - second['T_q_initial'][other]).max(), .01)

        # The same for the pi models: drop L_M in half of fold 0.
        changed = L_M.copy()
        changed[np.flatnonzero(labels == 0)[::2], 0] = np.nan
        second = CVTMLEB(Y, A, L_O, changed, [1], folds=labels, return_intermediates=True)
        for fold, same in ((0, True), (1, False)):
            for key in ('pi_A', 'pi_RA'):
                left, right = (out['models'][fold][key].predict_proba(np.column_stack((L_O, np.zeros((len(Y), 2)))))
                               for out in (first, second))
                self.assertEqual(np.array_equal(left, right), same)
            left, right = (out['models'][fold]['pi_RL'][0].predict_proba(L_O) for out in (first, second))
            self.assertEqual(np.array_equal(left, right), same)

    def test_default_lookback_is_tmle_b(self):
        Y, A, L_O, L_M = simulate(1500, 9, q=3)
        C = np.column_stack((np.ones(len(Y), dtype=bool),
                             np.logical_and.accumulate(~np.isnan(L_M), axis=1)))
        new = CVTMLEB_MODULE.fit_pi_RL(L_O, L_M, C, [0, 1, 2, 3], 'logistic')
        old = FIT_PI_RL_B(L_O, L_M, 'logistic')
        for k, (left, right) in enumerate(zip(new, old)):
            X = np.column_stack((L_O, np.nan_to_num(L_M[:, :k])))
            np.testing.assert_array_equal(left.predict_proba(X), right.predict_proba(X))
        np.testing.assert_array_equal(
            CVTMLEB(Y, A, L_O, L_M, [1, 0], random_state=0),
            CVTMLEB(Y, A, L_O, L_M, [1, 0], random_state=0, lookback=[1, 1, 1]))

    def test_lookback_ignores_the_skipped_column(self):
        Y, A, L_O, L_M = simulate(3000, 10, q=4)
        out = CVTMLEB(Y, A, L_O, L_M, [1, 0], random_state=0, lookback=[1, 1, 1, 2],
                      return_intermediates=True)
        self.assertEqual(out['columns_per_stage'], [0, 1, 2, 2])
        # 2 L_O columns plus the known L_M columns.
        for models in out['models']:
            self.assertEqual([model.n_features_in_ for model in models['pi_RL']], [2, 3, 4, 4])
        np.testing.assert_allclose(out['influence'].mean(axis=0), 0, atol=1e-7)
        # Stages 2 and 3 have the same regression target, so logistic nu is zero.
        np.testing.assert_allclose(out['nu_backward'][2], 0, atol=1e-8)
        c3 = ~np.isnan(L_M[:, :3]).any(axis=1)
        np.testing.assert_allclose(out['T_updated'][2][c3], out['T_updated'][3][c3], atol=1e-6)

    def test_full_lookback_is_close_to_a(self):
        Y, A, L_O, L_M = simulate(4000, 11, q=3)
        folds = make_folds(len(Y), 5, random_state=0)
        left = CVTMLEB(Y, A, L_O, L_M, [1, 0], folds=folds, lookback=[1, 2, 3], return_inference=True)
        right = CVTMLEA(Y, A, L_O, L_M, [1, 0], folds=folds, return_inference=True)
        np.testing.assert_allclose(left['estimates'], right['estimates'], atol=.005)
        np.testing.assert_allclose(left['se'], right['se'], rtol=.1)

    def test_invalid_lookback_raises(self):
        Y, A, L_O, L_M = simulate(400, 12, q=3)
        for lookback in ([1, 1], [1, 1, 1.5], [2, 1, 1], [1, 0, 1], [1, 1, 4], [1, 1, 3], [True, 1, 1], 2):
            with self.assertRaisesRegex(ValueError, 'lookback'):
                CVTMLEB(Y, A, L_O, L_M, [1], lookback=lookback)

    def test_lookback_weights_match_direct_fits(self):
        # Oracle: refit every pi_RL stage by hand with exactly the allowed columns.
        Y, A, L_O, L_M = simulate(2500, 14, q=4)
        labels = make_folds(len(Y), 3, random_state=0)
        seen = np.logical_and.accumulate(~np.isnan(L_M), axis=1)
        C = np.column_stack((np.ones(len(Y), dtype=bool), seen))
        columns = [0, 1, 2, 2]
        out = CVTMLEB(Y, A, L_O, L_M, [1], folds=labels, lookback=[1, 1, 1, 2],
                      return_intermediates=True)
        for v in range(3):
            for k, count in enumerate(columns, start=1):
                X = np.column_stack((L_O, L_M[:, :count]))
                train = (labels != v) & C[:, k - 1]
                rows = (labels == v) & C[:, k - 1]
                direct = LogisticRegression(C=np.inf, max_iter=2000).fit(X[train], C[train, k])
                fitted = out['models'][v]['pi_RL'][k - 1].predict_proba(X[rows])[:, 1]
                np.testing.assert_allclose(fitted, direct.predict_proba(X[rows])[:, 1], atol=1e-3)

    def test_lookback_regressions_and_weights_use_only_allowed_columns(self):
        Y, A, L_O, L_M = simulate(1500, 15, q=4)
        C = np.column_stack((np.ones(len(Y), dtype=bool),
                             np.logical_and.accumulate(~np.isnan(L_M), axis=1)))
        labels = make_folds(len(Y), 3, random_state=0)
        log = []

        def record(X, y):
            log.append(np.array(X))
            return estimate_logistic_regression(X, y)

        suite = dict(LOGISTIC_LINK_FUNCTION_SUITE, estimate_eta_0=record)
        out = CVTMLEB(Y, A, L_O, L_M, [1], folds=labels, lookback=[1, 1, 1, 2],
                      link_function_suite=suite, return_intermediates=True)
        expected = []
        for k, count in ((4, 2), (3, 2), (2, 1), (1, 0)):
            for v in range(3):
                rows = (labels != v) & C[:, k]
                expected.append(np.column_stack((np.ones(rows.sum()), L_O[rows], L_M[rows, :count])))
        self.assertEqual(len(log), len(expected))
        for left, right in zip(log, expected):
            np.testing.assert_array_equal(left, right)
        # The stage-0 residual equation, with weights rebuilt from the stage models.
        for k, count in ((4, 2), (3, 2), (2, 1), (1, 0)):
            weight = np.full(len(Y), np.nan)
            for v in range(3):
                rows = (labels == v) & C[:, k]
                product = np.ones(rows.sum())
                for h, kept in enumerate([0, 1, 2, 2][:k]):
                    X = np.column_stack((L_O[rows], L_M[rows, :kept]))
                    product *= out['models'][v]['pi_RL'][h].predict_proba(X)[:, -1]
                weight[rows] = 1 / product
            rows = C[:, k]
            residual = out['T_updated'][k][rows, 0] - out['T_updated'][k - 1][rows, 0]
            self.assertLess(abs(np.sum(weight[rows] * residual)) / weight[rows].sum(), 1e-7)

    def test_fold_with_no_held_out_rows_of_a_target(self):
        for fit in (CVTMLEA, CVTMLEB):
            Y, A, L_O, L_M = simulate(900, 16, joint=True)
            complete = ~np.isnan(A) & ~np.isnan(L_M).any(axis=1)
            labels = make_folds(len(Y), 3, random_state=0)
            labels[complete & (A == 1) & (labels == 0)] = 1   # fold 0 holds out no A == 1
            out = fit(Y, A, L_O, L_M, [1, 0], folds=labels, return_inference=True)
            self.assertTrue(np.isfinite(out['estimates']).all() and np.isfinite(out['se']).all())

    def test_three_exposure_levels(self):
        Y, A, L_O, L_M = simulate(2500, 13)
        rng = np.random.default_rng(13)
        A = np.where((A == 1) & (rng.random(len(A)) < .5), 2., A)
        for fit in (CVTMLEA, CVTMLEB):
            out = fit(Y, A, L_O, L_M, [0, 1, 2], random_state=0, return_inference=True)
            self.assertEqual(out['estimates'].shape, (3,))
            self.assertTrue(((out['estimates'] > 0) & (out['estimates'] < 1)).all())

    @unittest.skipUnless(os.environ.get('RUN_SLOW'), 'set RUN_SLOW=1 for Monte Carlo')
    def test_monte_carlo_coverage_with_random_forests(self):
        reps, n, a = int(os.environ.get('CV_REPS', 100)), 1500, np.array([1, 0])
        psi = np.array([truth(1), truth(0)])
        forest = Bounded(RandomForestClassifier(n_estimators=100, min_samples_leaf=5, random_state=0))
        regressor = Bounded(RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=0))
        estimators = {key: forest for key in ('pi_A', 'pi_RA', 'pi_RL')}
        suite = dict(LOGISTIC_LINK_FUNCTION_SUITE, regression=regressor)
        results = {'CVTMLEB': [], 'TMLEB': []}
        for rep in range(reps):
            Y, A, L_O, L_M = simulate(n, 1000 + rep)
            for name, fit, extra in (('CVTMLEB', CVTMLEB, {'random_state': rep}),
                                     ('TMLEB', TMLEB, {})):
                out = fit(Y, A, L_O, L_M, a, estimators=estimators,
                          link_function_suite=suite, return_inference=True, **extra)
                results[name].append(np.column_stack((out['estimates'], out['se'])))
        summary = {}
        for name, rows in results.items():
            rows = np.array(rows)
            estimates, se = rows[..., 0], rows[..., 1]
            covered = np.abs(estimates - psi) <= 1.959964 * se
            summary[name] = {
                'bias': estimates.mean(axis=0) - psi,
                'sd': estimates.std(axis=0, ddof=1),
                'mean_se': se.mean(axis=0),
                'coverage': covered.mean(axis=0),
            }
        print('\nMonte Carlo,', reps, 'reps, n =', n, 'random forests, truth', psi)
        for name, values in summary.items():
            print(name, {key: np.round(value, 4) for key, value in values.items()})
        self.assertTrue((summary['CVTMLEB']['coverage'] >= .88).all())


if __name__ == '__main__':
    unittest.main()
