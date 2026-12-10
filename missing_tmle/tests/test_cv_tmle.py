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
from missing_tmle.tmle_b import fit_confounder_observed_models as FIT_CONFOUNDER_OBSERVED_MODELS_B  # noqa: E402

warnings.filterwarnings('ignore', category=FutureWarning)


def simulate(n, seed, n_missing_confounders=2, joint=False):
    """Binary exposure and outcome, continuous observed_confounders, n_missing_confounders continuous missing_confounders, MAR-style missingness."""
    rng = np.random.default_rng(seed)
    observed_confounders = rng.normal(size=(n, 2))
    missing_confounders = rng.normal(size=(n,
                                           n_missing_confounders)) + .5 * observed_confounders[:, :1]
    exposure = rng.binomial(1,
                            expit(-.2 + .5 * observed_confounders[:, 0] - .4 * missing_confounders[:, 0])).astype(float)
    outcome = rng.binomial(1,
                           expit(-.5 + exposure + .4 * observed_confounders[:, 1] + .5 * missing_confounders.sum(axis=1))).astype(float)
    if joint:
        observed = rng.random(n) < expit(1.5 + .5 * observed_confounders[:, 0])
        missing_confounders[~observed] = np.nan
    else:
        for stage in range(n_missing_confounders):
            observed = rng.random(n) < expit(1.5 + .5 * observed_confounders[:, 0] - .2 * stage)
            missing_confounders[~observed, stage] = np.nan
    exposure_observed = rng.random(n) < expit(1.5 + .3 * observed_confounders[:, 0])
    exposure[~exposure_observed] = np.nan
    return outcome, exposure, observed_confounders, missing_confounders


def truth(target_exposure, n_missing_confounders=2, n=2_000_000, seed=99):
    rng = np.random.default_rng(seed)
    observed_confounders = rng.normal(size=(n, 2))
    missing_confounders = rng.normal(size=(n,
                                           n_missing_confounders)) + .5 * observed_confounders[:, :1]
    return expit(-.5 + target_exposure + .4 * observed_confounders[:, 1] + .5 * missing_confounders.sum(axis=1)).mean()


# Row ids: observed_confounders[:, 0] is continuous, so its values identify rows.
FIT_LOG = []


class RecordingClassifier:
    """Logistic regression that records the rows (by observed_confounders[:, 0]) it was fitted on."""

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
            outcome, exposure, observed_confounders, missing_confounders = simulate(600, 1,
                                                                                    joint=joint)
            labels = make_folds(len(outcome), 3, random_state=0)
            ids = np.round(observed_confounders[:, 0], 12)
            suite = dict(LOGISTIC_LINK_FUNCTION_SUITE,
                         estimate_outcome_model=RecordingRegression(id_column=2),
                         estimate_backward_model=RecordingRegression(id_column=1))
            FIT_LOG.clear()
            out = fit(outcome, exposure, observed_confounders, missing_confounders,
                      np.array([1, 0]), folds=labels,
                      estimators={key: RecordingClassifier() for key in ('exposure',
                                                                         'exposure_observed',
                                                                         'confounder_observed')},
                      link_function_suite=suite, return_intermediates=True)
            np.testing.assert_array_equal(out['folds'], labels)
            self.assertGreater(len(FIT_LOG), 3 * 4)
            for seen in FIT_LOG:
                # Every fit uses rows from exactly one training set.
                folds_seen = {labels[ids == value][0] for value in seen}
                self.assertEqual(len(folds_seen), 2)

    def test_pooled_targeting_equations_hold(self):
        for fit, joint in ((CVTMLEA, True), (CVTMLEA, False), (CVTMLEB, False)):
            outcome, exposure, observed_confounders, missing_confounders = simulate(1500, 2,
                                                                                    joint=joint)
            out = fit(outcome, exposure, observed_confounders, missing_confounders,
                      np.array([1, 0]), random_state=1,
                      return_intermediates=True)
            self.assertEqual(out['influence'].shape, (1500, 2))
            np.testing.assert_allclose(out['influence'].mean(axis=0), 0, atol=1e-7)
            for stage in out['targeting_diagnostics'].values():
                stages = stage.values() if isinstance(stage, dict) else [stage]
                for diagnostics in stages:
                    for diagnostic in diagnostics:
                        self.assertLess(diagnostic['weighted_mean_error'], 1e-8)
            np.testing.assert_allclose(out['targeted_baseline_predictions'].mean(axis=0),
                                       out['estimates'])
            self.assertTrue(np.isfinite(out['targeted_baseline_predictions']).all())

    def test_tmle_a_and_tmle_b_agree_with_one_partially_observed_confounder(self):
        outcome, exposure, observed_confounders, missing_confounders = simulate(1200, 3,
                                                                                n_missing_confounders=1)
        target_exposures = np.array([1, 0])
        left = CVTMLEA(outcome, exposure, observed_confounders, missing_confounders,
                       target_exposures, folds=4, random_state=5, return_inference=True)
        right = CVTMLEB(outcome, exposure, observed_confounders, missing_confounders,
                        target_exposures, folds=4, random_state=5, return_inference=True)
        np.testing.assert_allclose(left['estimates'], right['estimates'], rtol=1e-10)
        np.testing.assert_allclose(left['se'], right['se'], rtol=1e-10)

    def test_close_to_full_sample_tmle_with_parametric_models(self):
        for cv, full, joint in ((CVTMLEA, TMLEA, True), (CVTMLEB, TMLEB, False)):
            outcome, exposure, observed_confounders, missing_confounders = simulate(4000, 4,
                                                                                    joint=joint)
            target_exposures = np.array([1, 0])
            cross = cv(outcome, exposure, observed_confounders, missing_confounders,
                       target_exposures, random_state=0, return_inference=True)
            plain = full(outcome, exposure, observed_confounders, missing_confounders,
                         target_exposures, return_inference=True)
            np.testing.assert_allclose(cross['estimates'], plain['estimates'], atol=.01)
            np.testing.assert_allclose(cross['se'], plain['se'], rtol=.1)

    def test_default_return_and_reproducible_folds(self):
        outcome, exposure, observed_confounders, missing_confounders = simulate(800, 6)
        first = CVTMLEB(outcome, exposure, observed_confounders, missing_confounders, [1],
                        random_state=2)
        second = CVTMLEB(outcome, exposure, observed_confounders, missing_confounders, [1],
                         random_state=2)
        self.assertEqual(first.shape, (1,))
        np.testing.assert_array_equal(first, second)

    def test_fold_without_a_target_raises(self):
        outcome, exposure, observed_confounders, missing_confounders = simulate(400, 7, joint=True)
        complete = ~np.isnan(exposure) & ~np.isnan(missing_confounders).any(axis=1)
        labels = np.zeros(len(outcome), dtype=int)
        labels[complete & (exposure == 1)] = 1        # fold 1's training set has no exposure == 1
        with self.assertRaisesRegex(ValueError, 'fold 1'):
            CVTMLEA(outcome, exposure, observed_confounders, missing_confounders, [1], folds=labels)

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
        # Change outcome in fold 0 only. Fold 0's outcome_model must not move; fold 1's must.
        outcome, exposure, observed_confounders, missing_confounders = simulate(900, 8)
        labels = make_folds(len(outcome), 3, random_state=0)
        changed = np.where(labels == 0, 1 - outcome, outcome)
        first, second = (CVTMLEB(y, exposure, observed_confounders, missing_confounders, [1],
                                 folds=labels, return_intermediates=True)
                         for y in (outcome, changed))
        held_out = (labels == 0) & ~np.isnan(missing_confounders).any(axis=1)
        np.testing.assert_array_equal(first['initial_outcome_predictions'][held_out],
                                      second['initial_outcome_predictions'][held_out])
        other = (labels == 1) & ~np.isnan(missing_confounders).any(axis=1)
        self.assertGreater(np.abs(first['initial_outcome_predictions'][other] - second['initial_outcome_predictions'][other]).max(), .01)

        # The same for the probability models: drop missing_confounders in half of fold 0.
        changed = missing_confounders.copy()
        changed[np.flatnonzero(labels == 0)[::2], 0] = np.nan
        second = CVTMLEB(outcome, exposure, observed_confounders, changed, [1], folds=labels,
                         return_intermediates=True)
        for fold, same in ((0, True), (1, False)):
            for key in ('exposure', 'exposure_observed'):
                left, right = (out['models'][fold][key].predict_proba(np.column_stack((observed_confounders, np.zeros((len(outcome), 2)))))
                               for out in (first, second))
                self.assertEqual(np.array_equal(left, right), same)
            left, right = (out['models'][fold]['confounder_observed'][0].predict_proba(observed_confounders) for out in (first, second))
            self.assertEqual(np.array_equal(left, right), same)

    def test_default_lookback_is_tmle_b(self):
        outcome, exposure, observed_confounders, missing_confounders = simulate(1500, 9,
                                                                                n_missing_confounders=3)
        observed_through_stage = np.column_stack((np.ones(len(outcome), dtype=bool),
                                                  np.logical_and.accumulate(~np.isnan(missing_confounders), axis=1)))
        new = CVTMLEB_MODULE.fit_confounder_observed_models(observed_confounders,
                                                            missing_confounders,
                                                            observed_through_stage, [0, 1, 2, 3],
                                                            'logistic')
        old = FIT_CONFOUNDER_OBSERVED_MODELS_B(observed_confounders, missing_confounders,
                                               'logistic')
        for stage, (left, right) in enumerate(zip(new, old)):
            X = np.column_stack((observed_confounders,
                                 np.nan_to_num(missing_confounders[:, :stage])))
            np.testing.assert_array_equal(left.predict_proba(X), right.predict_proba(X))
        np.testing.assert_array_equal(
            CVTMLEB(outcome, exposure, observed_confounders, missing_confounders, [1, 0],
                    random_state=0),
            CVTMLEB(outcome, exposure, observed_confounders, missing_confounders, [1, 0],
                    random_state=0, lookback=[1, 1, 1]))

    def test_lookback_ignores_the_skipped_column(self):
        outcome, exposure, observed_confounders, missing_confounders = simulate(3000, 10,
                                                                                n_missing_confounders=4)
        out = CVTMLEB(outcome, exposure, observed_confounders, missing_confounders, [1, 0],
                      random_state=0, lookback=[1, 1, 1, 2],
                      return_intermediates=True)
        self.assertEqual(out['columns_per_stage'], [0, 1, 2, 2])
        # 2 observed_confounders columns plus the known missing_confounders columns.
        for models in out['models']:
            self.assertEqual([model.n_features_in_ for model in models['confounder_observed']],
                             [2, 3, 4, 4])
        np.testing.assert_allclose(out['influence'].mean(axis=0), 0, atol=1e-7)
        # Stages 2 and 3 have the same regression target, so logistic nu is zero.
        np.testing.assert_allclose(out['backward_fluctuations'][2], 0, atol=1e-8)
        c3 = ~np.isnan(missing_confounders[:, :3]).any(axis=1)
        np.testing.assert_allclose(out['targeted_stage_predictions'][2][c3],
                                   out['targeted_stage_predictions'][3][c3], atol=1e-6)

    def test_full_lookback_is_close_to_tmle_a(self):
        outcome, exposure, observed_confounders, missing_confounders = simulate(4000, 11,
                                                                                n_missing_confounders=3)
        folds = make_folds(len(outcome), 5, random_state=0)
        left = CVTMLEB(outcome, exposure, observed_confounders, missing_confounders, [1, 0],
                       folds=folds, lookback=[1, 2, 3], return_inference=True)
        right = CVTMLEA(outcome, exposure, observed_confounders, missing_confounders, [1, 0],
                        folds=folds, return_inference=True)
        np.testing.assert_allclose(left['estimates'], right['estimates'], atol=.005)
        np.testing.assert_allclose(left['se'], right['se'], rtol=.1)

    def test_invalid_lookback_raises(self):
        outcome, exposure, observed_confounders, missing_confounders = simulate(400, 12,
                                                                                n_missing_confounders=3)
        for lookback in ([1, 1], [1, 1, 1.5], [2, 1, 1], [1, 0, 1], [1, 1, 4], [1, 1, 3], [True, 1, 1], 2):
            with self.assertRaisesRegex(ValueError, 'lookback'):
                CVTMLEB(outcome, exposure, observed_confounders, missing_confounders, [1],
                        lookback=lookback)

    def test_lookback_weights_match_direct_fits(self):
        # Oracle: refit every confounder_observed_model stage by hand with exactly the allowed
        # columns.
        outcome, exposure, observed_confounders, missing_confounders = simulate(2500, 14,
                                                                                n_missing_confounders=4)
        labels = make_folds(len(outcome), 3, random_state=0)
        seen = np.logical_and.accumulate(~np.isnan(missing_confounders), axis=1)
        observed_through_stage = np.column_stack((np.ones(len(outcome), dtype=bool), seen))
        columns = [0, 1, 2, 2]
        out = CVTMLEB(outcome, exposure, observed_confounders, missing_confounders, [1],
                      folds=labels, lookback=[1, 1, 1, 2],
                      return_intermediates=True)
        for fold in range(3):
            for stage, count in enumerate(columns, start=1):
                X = np.column_stack((observed_confounders, missing_confounders[:, :count]))
                train = (labels != fold) & observed_through_stage[:, stage - 1]
                rows = (labels == fold) & observed_through_stage[:, stage - 1]
                direct = LogisticRegression(C=np.inf, max_iter=2000).fit(X[train],
                                                                         observed_through_stage[train, stage])
                fitted = out['models'][fold]['confounder_observed'][stage - 1].predict_proba(X[rows])[:, 1]
                np.testing.assert_allclose(fitted, direct.predict_proba(X[rows])[:, 1], atol=1e-3)

    def test_lookback_regressions_and_weights_use_only_allowed_columns(self):
        outcome, exposure, observed_confounders, missing_confounders = simulate(1500, 15,
                                                                                n_missing_confounders=4)
        observed_through_stage = np.column_stack((np.ones(len(outcome), dtype=bool),
                                                  np.logical_and.accumulate(~np.isnan(missing_confounders), axis=1)))
        labels = make_folds(len(outcome), 3, random_state=0)
        log = []

        def record(X, y):
            log.append(np.array(X))
            return estimate_logistic_regression(X, y)

        suite = dict(LOGISTIC_LINK_FUNCTION_SUITE, estimate_backward_model=record)
        out = CVTMLEB(outcome, exposure, observed_confounders, missing_confounders, [1],
                      folds=labels, lookback=[1, 1, 1, 2],
                      link_function_suite=suite, return_intermediates=True)
        expected = []
        for stage, count in ((4, 2), (3, 2), (2, 1), (1, 0)):
            for fold in range(3):
                rows = (labels != fold) & observed_through_stage[:, stage]
                expected.append(np.column_stack((np.ones(rows.sum()), observed_confounders[rows],
                                                 missing_confounders[rows, :count])))
        self.assertEqual(len(log), len(expected))
        for left, right in zip(log, expected):
            np.testing.assert_array_equal(left, right)
        # The stage-0 residual equation, with weights rebuilt from the stage models.
        for stage, count in ((4, 2), (3, 2), (2, 1), (1, 0)):
            weight = np.full(len(outcome), np.nan)
            for fold in range(3):
                rows = (labels == fold) & observed_through_stage[:, stage]
                product = np.ones(rows.sum())
                for earlier_stage, kept in enumerate([0, 1, 2, 2][:stage]):
                    X = np.column_stack((observed_confounders[rows],
                                         missing_confounders[rows, :kept]))
                    product *= out['models'][fold]['confounder_observed'][earlier_stage].predict_proba(X)[:, -1]
                weight[rows] = 1 / product
            rows = observed_through_stage[:, stage]
            residual = out['targeted_stage_predictions'][stage][rows, 0] - out['targeted_stage_predictions'][stage - 1][rows, 0]
            self.assertLess(abs(np.sum(weight[rows] * residual)) / weight[rows].sum(), 1e-7)

    def test_fold_with_no_held_out_rows_of_a_target(self):
        for fit in (CVTMLEA, CVTMLEB):
            outcome, exposure, observed_confounders, missing_confounders = simulate(900, 16,
                                                                                    joint=True)
            complete = ~np.isnan(exposure) & ~np.isnan(missing_confounders).any(axis=1)
            labels = make_folds(len(outcome), 3, random_state=0)
            labels[complete & (exposure == 1) & (labels == 0)] = 1   # fold 0 holds out no exposure == 1
            out = fit(outcome, exposure, observed_confounders, missing_confounders, [1, 0],
                      folds=labels, return_inference=True)
            self.assertTrue(np.isfinite(out['estimates']).all() and np.isfinite(out['se']).all())

    def test_three_exposure_levels(self):
        outcome, exposure, observed_confounders, missing_confounders = simulate(2500, 13)
        rng = np.random.default_rng(13)
        exposure = np.where((exposure == 1) & (rng.random(len(exposure)) < .5), 2., exposure)
        for fit in (CVTMLEA, CVTMLEB):
            out = fit(outcome, exposure, observed_confounders, missing_confounders, [0, 1, 2],
                      random_state=0, return_inference=True)
            self.assertEqual(out['estimates'].shape, (3,))
            self.assertTrue(((out['estimates'] > 0) & (out['estimates'] < 1)).all())

    @unittest.skipUnless(os.environ.get('RUN_SLOW'), 'set RUN_SLOW=1 for Monte Carlo')
    def test_monte_carlo_coverage_with_random_forests(self):
        reps, n, target_exposures = int(os.environ.get('CV_REPS', 100)), 1500, np.array([1, 0])
        psi = np.array([truth(1), truth(0)])
        forest = Bounded(RandomForestClassifier(n_estimators=100, min_samples_leaf=5, random_state=0))
        regressor = Bounded(RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=0))
        estimators = {key: forest for key in ('exposure', 'exposure_observed',
                                              'confounder_observed')}
        suite = dict(LOGISTIC_LINK_FUNCTION_SUITE, regression=regressor)
        results = {'CVTMLEB': [], 'TMLEB': []}
        for rep in range(reps):
            outcome, exposure, observed_confounders, missing_confounders = simulate(n, 1000 + rep)
            for name, fit, extra in (('CVTMLEB', CVTMLEB, {'random_state': rep}),
                                     ('TMLEB', TMLEB, {})):
                out = fit(outcome, exposure, observed_confounders, missing_confounders,
                          target_exposures, estimators=estimators,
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
