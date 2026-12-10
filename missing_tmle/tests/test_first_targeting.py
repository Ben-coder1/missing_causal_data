"""Numerical and observation-subset checks for Algorithm 1."""

import sys
import unittest
import warnings
from unittest.mock import patch
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyRegressor

SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC))
from missing_tmle.link_function_suites import (
    estimate_fluctuation_bisection,
    estimate_logistic_fluctuation,
)
from missing_tmle import link_function_suites

from missing_tmle import tmle_a as tmle  # noqa: E402


class FirstTargetingTests(unittest.TestCase):
    def test_model_objects_mixed_with_names_are_copied(self):
        rng = np.random.default_rng(11)
        n = 500
        exposure = rng.integers(0, 3, n).astype(float)
        observed_confounders = rng.normal(size=(n, 1))
        missing_confounders = rng.normal(size=(n, 1))
        outcome = rng.binomial(1, .5, n)
        exposure[::5] = np.nan
        missing_confounders[::7] = np.nan
        classifier = LogisticRegression(C=np.inf, max_iter=2000)
        outcome_regression = DummyRegressor()
        suite = link_function_suites.LOGISTIC_LINK_FUNCTION_SUITE.copy()
        suite['regression'] = outcome_regression
        choices = {'exposure': classifier, 'exposure_observed': classifier,
                   'confounder_observed': 'logistic'}
        result = tmle.TMLEA(outcome, exposure, observed_confounders, missing_confounders, [2, 0],
                            estimators=choices,
                            link_function_suite=suite, return_intermediates=True)
        self.assertTrue(np.isfinite(result['estimates']).all())
        self.assertFalse(hasattr(classifier, 'classes_'))
        self.assertFalse(hasattr(outcome_regression, 'constant_'))
        self.assertIsNot(result['models']['exposure'], result['models']['exposure_observed'])
        self.assertIsNot(result['outcome_model'], result['baseline_models'][0])
        self.assertIsNot(result['baseline_models'][0], result['baseline_models'][1])

    def test_inverse_link_boundary_warnings(self):
        warn = link_function_suites.warn_inverse_link_boundaries
        with self.assertWarnsRegex(RuntimeWarning, 'rounded to exactly'):
            warn(expit(np.array([-1000., 1000.])), expit, 'test')
        with self.assertWarnsRegex(RuntimeWarning, 'underflowed'):
            warn(np.exp(np.array([-1000.])), np.exp, 'test')
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter('always')
            warn(expit(np.array([-3., 3.])), expit, 'test')
            warn(np.array([0., 1.]), lambda x: x, 'identity is unbounded')
        self.assertEqual(emitted, [])

    def test_always_observed_cases_and_reported_errors(self):
        rng = np.random.default_rng(88)
        n = 500
        full_exposure = rng.integers(0, 3, n).astype(float)
        observed_confounders = rng.normal(size=(n, 1))
        full_missing_confounders = rng.normal(size=(n, 1))
        outcome = rng.binomial(1, expit(-.5 + .2 * full_exposure))
        for missing_a, missing_l in [(False, False), (False, True), (True, False)]:
            with self.subTest(missing_a=missing_a, missing_l=missing_l):
                exposure, missing_confounders = (
                    full_exposure.copy(),
                    full_missing_confounders.copy(),
                )
                if missing_a:
                    exposure[::5] = np.nan
                if missing_l:
                    missing_confounders[::7] = np.nan
                result = tmle.TMLEA(outcome, exposure, observed_confounders, missing_confounders,
                                    [2, 0], return_intermediates=True)
                self.assertTrue(np.isfinite(result['estimates']).all())
                if not missing_a:
                    p = tmle.predict_class_probability(result['models']['exposure_observed'],
                                                       np.zeros((3, 2)), True)
                    np.testing.assert_array_equal(p, np.ones(3))
                if not missing_l:
                    p = tmle.predict_class_probability(result['models']['confounder_observed'],
                                                       observed_confounders, True)
                    np.testing.assert_array_equal(p, np.ones(n))
                for stage in ('step_3', 'step_5'):
                    for diagnostic in result['targeting_diagnostics'][stage]:
                        self.assertTrue(diagnostic['converged'])
                        self.assertLessEqual(diagnostic['weighted_mean_error'], 1e-8)
                        self.assertEqual(diagnostic['residual_tolerance'], 1e-8)
                        self.assertEqual(diagnostic['fluctuation_tolerance'], 1e-8)

    def test_numerical_check_rejects_bad_solver_and_overflow(self):
        check = link_function_suites.check_fluctuation_solution
        with self.assertRaisesRegex(RuntimeError, 'weighted-mean error'):
            check(1., np.zeros(2), np.ones(2), 20., expit)
        with self.assertRaisesRegex(ValueError, 'overflowing'):
            check(1., np.full(2, 1000.), np.ones(2), 0., np.exp)
        # SciPy expit safely handles exponentials at extreme input values.
        with np.errstate(over='raise'):
            diagnostic = check(1., np.array([-1000., 1000.]), np.ones(2), 0., expit)
        self.assertEqual(diagnostic['weighted_mean_error'], 0.)

    def test_step_four_shared_regression_and_override(self):
        rng = np.random.default_rng(101)
        n = 400
        exposure = rng.integers(0, 3, n).astype(float)
        observed_confounders = rng.normal(size=(n, 2))
        missing_confounders = rng.normal(size=(n, 1))
        outcome = rng.binomial(1, expit(-.5 + .3 * exposure + .2 * observed_confounders[:, 0]))
        exposure[::5] = np.nan
        missing_confounders[::7] = np.nan
        targets = [2, 0]
        all_confounders_observed = ~np.isnan(missing_confounders).any(axis=1)
        complete_case = all_confounders_observed & ~np.isnan(exposure)
        shared = unittest.mock.Mock(wraps=link_function_suites.estimate_logistic_regression)
        suite = link_function_suites.LOGISTIC_LINK_FUNCTION_SUITE.copy()
        suite['regression'] = shared
        result = tmle.TMLEA(outcome, exposure, observed_confounders, missing_confounders, targets,
                            link_function_suite=suite,
                            return_intermediates=True)
        self.assertEqual(shared.call_count, 3)  # One pooled outcome_model, two baseline_models.
        np.testing.assert_array_equal(shared.call_args_list[0].args[1], outcome[complete_case])
        X = np.column_stack((np.ones(all_confounders_observed.sum()),
                             observed_confounders[all_confounders_observed]))
        for target_index in range(len(targets)):
            call = shared.call_args_list[target_index + 1]
            np.testing.assert_array_equal(call.args[0], X)
            np.testing.assert_array_equal(call.args[1],
                                          result['targeted_outcome_predictions'][all_confounders_observed, target_index])
            reference = sm.GLM(result['targeted_outcome_predictions'][all_confounders_observed, target_index], X,
                               family=sm.families.Binomial()).fit()
            np.testing.assert_allclose(result['initial_baseline_predictions'][all_confounders_observed, target_index],
                                       reference.predict(X))
        self.assertTrue(np.isnan(result['initial_baseline_predictions'][~all_confounders_observed]).all())
        self.assertNotIn('estimate_backward_model', suite)

        shared.reset_mock()
        override = unittest.mock.Mock(wraps=link_function_suites.estimate_logistic_regression)
        suite['estimate_backward_model'] = override
        tmle.TMLEA(outcome, exposure, observed_confounders, missing_confounders, targets,
                   link_function_suite=suite)
        self.assertEqual(shared.call_count, 1)
        self.assertEqual(override.call_count, 2)

    def test_logistic_solver_matches_offset_glm(self):
        outcome = np.array([0, 1, 0, 1, 1, 0.])
        offset = np.array([-2, 1, .5, -1, 2, -.5])
        weights = np.array([1, 3, 2, 5, 1, 4.])
        weighted_outcome_sum = np.sum(weights * outcome)
        fluctuation = estimate_logistic_fluctuation(weighted_outcome_sum, offset, weights, expit)
        reference = sm.GLM(outcome, np.ones((len(outcome), 1)),
                           offset=offset, freq_weights=weights,
                           family=sm.families.Binomial()).fit()
        self.assertAlmostEqual(fluctuation, reference.params[0], places=7)
        self.assertAlmostEqual(np.average(outcome - expit(offset + fluctuation),
                                          weights=weights), 0, places=8)
        scaled = estimate_logistic_fluctuation(weighted_outcome_sum * 1000, offset, weights * 1000,
                                               expit)
        self.assertAlmostEqual(fluctuation, scaled)

    def test_suite_solver_and_brent_fallback(self):
        rng = np.random.default_rng(7)
        n = 300
        exposure = rng.integers(0, 3, n).astype(float)
        observed_confounders = rng.normal(size=(n, 1))
        missing_confounders = rng.normal(size=(n, 1))
        outcome = rng.binomial(1, .5, n)
        exposure[::5] = np.nan
        missing_confounders[::7] = np.nan
        args = (outcome, exposure, observed_confounders, missing_confounders, [2, 0])
        with patch.object(link_function_suites, 'brentq',
                          wraps=link_function_suites.brentq) as brent:
            tmle.TMLEA(*args)
            self.assertEqual(brent.call_count, 4)  # Two targets, two targeting stages.
        suite = link_function_suites.LOGISTIC_LINK_FUNCTION_SUITE.copy()
        del suite['estimate_fluctuation']
        with patch.object(link_function_suites, 'brentq',
                          wraps=link_function_suites.brentq) as brent:
            tmle.TMLEA(*args, link_function_suite=suite, tolerance=1e-10)
            self.assertEqual(brent.call_count, 4)
        self.assertNotIn('estimate_fluctuation', suite)  # Caller dictionary unchanged.
        suite['estimate_fluctuation'] = unittest.mock.Mock(
            side_effect=estimate_logistic_fluctuation)
        tmle.TMLEA(*args, link_function_suite=suite, tolerance=1e-9)
        self.assertEqual(suite['estimate_fluctuation'].call_count, 4)
        self.assertEqual(suite['estimate_fluctuation'].call_args.kwargs['tolerance'], 1e-9)
        suite['estimate_fluctuation'] = estimate_fluctuation_bisection
        with patch.object(link_function_suites, 'bisect',
                          wraps=link_function_suites.bisect) as bisection:
            tmle.TMLEA(*args, link_function_suite=suite)
            self.assertEqual(bisection.call_count, 4)

    def test_expanded_bracket_and_custom_tolerance(self):
        outcome = np.array([0., 1.])
        fluctuation = estimate_fluctuation_bisection(3., np.full(2, 20.),
                                                     np.array([1., 3.]), expit, 1e-11)
        self.assertAlmostEqual(fluctuation, logit(.75) - 20, places=9)
        identity = lambda x: x
        fluctuation = estimate_fluctuation_bisection(70.,
                                                     np.array([1., 2.]),
                                                     np.array([1., 3.]), identity)
        self.assertAlmostEqual(fluctuation, 15.75, places=7)

    def test_invalid_or_boundary_inputs(self):
        for value in (0., 1.):
            with self.assertRaisesRegex(ValueError, 'finite logistic'):
                estimate_logistic_fluctuation(3 * value, np.zeros(3),
                                              np.ones(3), expit)
        with self.assertRaises(ValueError):
            estimate_fluctuation_bisection(1., [0, 0], [1, 1], expit, 0)
        with self.assertRaises(ValueError):
            estimate_fluctuation_bisection(1., [0, np.inf], [1, 1], expit)
        for weighted_outcome_sum in (-1., 3., np.nan, np.inf, [1.]):
            with self.assertRaises(ValueError):
                estimate_logistic_fluctuation(weighted_outcome_sum, [0, 0], [1, 1], expit)

    def test_multiclass_targeting_equations_and_alignment(self):
        rng = np.random.default_rng(42)
        n = 900
        exposure = rng.choice([2., 5., 9.], size=n)
        observed_confounders = rng.normal(size=(n, 2))
        missing_confounders = rng.normal(size=(n, 1))
        outcome = rng.binomial(1, expit(-1 + .15 * exposure + .2 * observed_confounders[:, 0]))
        exposure[::5] = np.nan
        missing_confounders[::7] = np.nan
        targets = np.array([9, 2, 5])
        result = tmle.TMLEA(outcome, exposure, observed_confounders, missing_confounders, targets,
                            return_intermediates=True)
        all_confounders_observed = ~np.isnan(missing_confounders).any(axis=1)
        complete_case = all_confounders_observed & ~np.isnan(exposure)
        confounders = np.column_stack((observed_confounders, missing_confounders))
        updated = result['targeted_outcome_predictions']
        self.assertEqual(updated.shape, (n, 3))
        self.assertTrue(np.isnan(updated[~all_confounders_observed]).all())
        self.assertTrue(np.isfinite(updated[all_confounders_observed & np.isnan(exposure)]).all())
        np.testing.assert_array_equal(result['target_exposures'], targets)
        for target_index, target_exposure in enumerate(targets):
            selected = complete_case & (exposure == target_exposure)
            models = result['models']
            predict = tmle.predict_class_probability
            weights = 1 / (
                predict(models['exposure'], confounders[selected], target_exposure)
                * predict(models['exposure_observed'], confounders[selected], True)
                * predict(models['confounder_observed'], observed_confounders[selected], True)
            )
            residual = np.average(outcome[selected] - updated[selected, target_index],
                                  weights=weights)
            self.assertAlmostEqual(residual, 0, places=8)
            np.testing.assert_allclose(
                updated[all_confounders_observed, target_index],
                expit(logit(result['initial_outcome_predictions'][all_confounders_observed, target_index])
                      + result['outcome_fluctuation'][target_index]))

        # Step 5 uses fractional T_1 responses only on all_confounders_observed == 1, but
        # generates updated T_0 predictions for the entire original sample.
        updated_0 = result['targeted_baseline_predictions']
        self.assertEqual(updated_0.shape, (n, 3))
        self.assertTrue(np.isfinite(updated_0).all())
        weights_0 = 1 / predict(result['models']['confounder_observed'],
                                observed_confounders[all_confounders_observed], True)
        X_all = np.column_stack((np.ones(n), observed_confounders))
        for target_index in range(len(targets)):
            residual = np.average(
                updated[all_confounders_observed, target_index]
                - updated_0[all_confounders_observed, target_index],
                weights=weights_0,
            )
            self.assertAlmostEqual(residual, 0, places=8)
            offset = logit(result['initial_baseline_predictions'][all_confounders_observed, target_index])
            reference = sm.GLM(updated[all_confounders_observed, target_index],
                               np.ones((all_confounders_observed.sum(), 1)),
                               offset=offset, freq_weights=weights_0,
                               family=sm.families.Binomial()).fit()
            self.assertAlmostEqual(result['baseline_fluctuation'][target_index],
                                   reference.params[0], places=7)
            expected = expit(logit(result['baseline_models'][target_index].predict(X_all))
                             + reference.params[0])
            np.testing.assert_allclose(updated_0[:, target_index], expected, atol=1e-8)

        # Step 6 averages all n subjects, preserves target order, and returns
        # only the estimates by default (including a length-one array).
        estimates = tmle.TMLEA(outcome, exposure, observed_confounders, missing_confounders,
                               targets)
        self.assertIsInstance(estimates, np.ndarray)
        self.assertEqual(estimates.shape, (3,))
        np.testing.assert_allclose(estimates, updated_0.mean(axis=0))
        np.testing.assert_allclose(result['estimates'], estimates)
        reordered = tmle.TMLEA(outcome, exposure, observed_confounders, missing_confounders,
                               targets[::-1])
        np.testing.assert_allclose(reordered, estimates[::-1])
        single = tmle.TMLEA(outcome, exposure, observed_confounders, missing_confounders,
                            [targets[0]])
        self.assertEqual(single.shape, (1,))
        np.testing.assert_allclose(single, estimates[:1])

    def test_confounder_observed_model_uses_observed_confounders_for_everyone(self):
        # With n_missing_confounders = 2 columns missing separately, all_confounders_observed must
        # mean "every missing_confounders column observed": a row missing only L_M2 counts as
        # all_confounders_observed = 0. The model is fitted on all n rows, including rows with
        # exposure missing, with observed_confounders as the only features.
        rng = np.random.default_rng(17)
        n = 800
        observed_confounders = rng.normal(size=(n, 2))
        missing_confounders = rng.normal(size=(n, 2))
        exposure = rng.binomial(1, .5, n).astype(float)
        outcome = rng.binomial(1, expit(-.3 + .5 * exposure + .4 * observed_confounders[:, 0]),
                               n).astype(float)
        missing_confounders[rng.random(n) < expit(-1.5 + observed_confounders[:, 0]), 0] = np.nan
        missing_confounders[rng.random(n) < expit(-1.0 - observed_confounders[:, 1]), 1] = np.nan
        # Missing exposures related to observed_confounders, so a fit restricted to observed
        # exposures would give a different model.
        exposure[rng.random(n) < expit(-1.0 + 1.5 * observed_confounders[:, 0])] = np.nan
        all_confounders_observed = ~np.isnan(missing_confounders).any(axis=1)
        only_second_missing = ~np.isnan(missing_confounders[:, 0]) & np.isnan(
            missing_confounders[:, 1]
        )
        self.assertTrue(only_second_missing.any())
        self.assertFalse(all_confounders_observed[only_second_missing].any())

        result = tmle.TMLEA(outcome, exposure, observed_confounders, missing_confounders, [0, 1],
                            return_intermediates=True)
        fitted = result['models']['confounder_observed']
        reference = LogisticRegression(C=np.inf, solver='lbfgs',
                                       max_iter=2000).fit(observed_confounders,
                                                          all_confounders_observed)
        self.assertEqual(fitted.n_features_in_, observed_confounders.shape[1])
        np.testing.assert_allclose(fitted.predict_proba(observed_confounders),
                                   reference.predict_proba(observed_confounders),
                                   rtol=1e-6, atol=1e-8)


if __name__ == '__main__':
    unittest.main()
