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
from missing_tmle.link_function_suites import estimate_epsilon_bisection, estimate_logistic_epsilon
from missing_tmle import link_function_suites

from missing_tmle import tmle_a as tmle  # noqa: E402


class FirstTargetingTests(unittest.TestCase):
    def test_model_objects_mixed_with_names_are_copied(self):
        rng = np.random.default_rng(11)
        n = 500
        A = rng.integers(0, 3, n).astype(float)
        L_O = rng.normal(size=(n, 1))
        L_M = rng.normal(size=(n, 1))
        Y = rng.binomial(1, .5, n)
        A[::5] = np.nan
        L_M[::7] = np.nan
        classifier = LogisticRegression(C=np.inf, max_iter=2000)
        outcome = DummyRegressor()
        suite = link_function_suites.LOGISTIC_LINK_FUNCTION_SUITE.copy()
        suite['regression'] = outcome
        choices = {'pi_A': classifier, 'pi_RA': classifier, 'pi_RL': 'logistic'}
        result = tmle.TMLEA(Y, A, L_O, L_M, [2, 0], estimators=choices,
                               link_function_suite=suite, return_intermediates=True)
        self.assertTrue(np.isfinite(result['estimates']).all())
        self.assertFalse(hasattr(classifier, 'classes_'))
        self.assertFalse(hasattr(outcome, 'constant_'))
        self.assertIsNot(result['models']['pi_A'], result['models']['pi_RA'])
        self.assertIsNot(result['eta_1'], result['eta_0'][0])
        self.assertIsNot(result['eta_0'][0], result['eta_0'][1])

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
        exposure = rng.integers(0, 3, n).astype(float)
        L_O = rng.normal(size=(n, 1))
        confounders = rng.normal(size=(n, 1))
        Y = rng.binomial(1, expit(-.5 + .2 * exposure))
        for missing_a, missing_l in [(False, False), (False, True), (True, False)]:
            with self.subTest(missing_a=missing_a, missing_l=missing_l):
                A, L_M = exposure.copy(), confounders.copy()
                if missing_a:
                    A[::5] = np.nan
                if missing_l:
                    L_M[::7] = np.nan
                result = tmle.TMLEA(Y, A, L_O, L_M, [2, 0], return_intermediates=True)
                self.assertTrue(np.isfinite(result['estimates']).all())
                if not missing_a:
                    p = tmle.predict_class_probability(result['models']['pi_RA'],
                                                         np.zeros((3, 2)), True)
                    np.testing.assert_array_equal(p, np.ones(3))
                if not missing_l:
                    p = tmle.predict_class_probability(result['models']['pi_RL'], L_O, True)
                    np.testing.assert_array_equal(p, np.ones(n))
                for stage in ('step_3', 'step_5'):
                    for diagnostic in result['targeting_diagnostics'][stage]:
                        self.assertTrue(diagnostic['converged'])
                        self.assertLessEqual(diagnostic['weighted_mean_error'], 1e-8)
                        self.assertEqual(diagnostic['residual_tolerance'], 1e-8)
                        self.assertEqual(diagnostic['epsilon_tolerance'], 1e-8)

    def test_numerical_check_rejects_bad_solver_and_overflow(self):
        check = link_function_suites.check_epsilon_solution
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
        A = rng.integers(0, 3, n).astype(float)
        L_O = rng.normal(size=(n, 2))
        L_M = rng.normal(size=(n, 1))
        Y = rng.binomial(1, expit(-.5 + .3 * A + .2 * L_O[:, 0]))
        A[::5] = np.nan
        L_M[::7] = np.nan
        targets = [2, 0]
        R_L = ~np.isnan(L_M).any(axis=1)
        R = R_L & ~np.isnan(A)
        shared = unittest.mock.Mock(wraps=link_function_suites.estimate_logistic_regression)
        suite = link_function_suites.LOGISTIC_LINK_FUNCTION_SUITE.copy()
        suite['regression'] = shared
        result = tmle.TMLEA(Y, A, L_O, L_M, targets, link_function_suite=suite,
                               return_intermediates=True)
        self.assertEqual(shared.call_count, 3)  # One pooled eta_1, two eta_0.
        np.testing.assert_array_equal(shared.call_args_list[0].args[1], Y[R])
        X = np.column_stack((np.ones(R_L.sum()), L_O[R_L]))
        for j in range(len(targets)):
            call = shared.call_args_list[j + 1]
            np.testing.assert_array_equal(call.args[0], X)
            np.testing.assert_array_equal(call.args[1], result['T_1_updated'][R_L, j])
            reference = sm.GLM(result['T_1_updated'][R_L, j], X,
                               family=sm.families.Binomial()).fit()
            np.testing.assert_allclose(result['T_0_initial'][R_L, j], reference.predict(X))
        self.assertTrue(np.isnan(result['T_0_initial'][~R_L]).all())
        self.assertNotIn('estimate_eta_0', suite)

        shared.reset_mock()
        override = unittest.mock.Mock(wraps=link_function_suites.estimate_logistic_regression)
        suite['estimate_eta_0'] = override
        tmle.TMLEA(Y, A, L_O, L_M, targets, link_function_suite=suite)
        self.assertEqual(shared.call_count, 1)
        self.assertEqual(override.call_count, 2)

    def test_logistic_solver_matches_offset_glm(self):
        Y = np.array([0, 1, 0, 1, 1, 0.])
        offset = np.array([-2, 1, .5, -1, 2, -.5])
        weights = np.array([1, 3, 2, 5, 1, 4.])
        k = np.sum(weights * Y)
        epsilon = estimate_logistic_epsilon(k, offset, weights, expit)
        reference = sm.GLM(Y, np.ones((len(Y), 1)),
                           offset=offset, freq_weights=weights,
                           family=sm.families.Binomial()).fit()
        self.assertAlmostEqual(epsilon, reference.params[0], places=7)
        self.assertAlmostEqual(np.average(Y - expit(offset + epsilon),
                                         weights=weights), 0, places=8)
        scaled = estimate_logistic_epsilon(k * 1000, offset, weights * 1000, expit)
        self.assertAlmostEqual(epsilon, scaled)

    def test_suite_solver_and_brent_fallback(self):
        rng = np.random.default_rng(7)
        n = 300
        A = rng.integers(0, 3, n).astype(float)
        L_O = rng.normal(size=(n, 1))
        L_M = rng.normal(size=(n, 1))
        Y = rng.binomial(1, .5, n)
        A[::5] = np.nan
        L_M[::7] = np.nan
        args = (Y, A, L_O, L_M, [2, 0])
        with patch.object(link_function_suites, 'brentq',
                          wraps=link_function_suites.brentq) as brent:
            tmle.TMLEA(*args)
            self.assertEqual(brent.call_count, 4)  # Two targets, two targeting stages.
        suite = link_function_suites.LOGISTIC_LINK_FUNCTION_SUITE.copy()
        del suite['estimate_epsilon']
        with patch.object(link_function_suites, 'brentq',
                          wraps=link_function_suites.brentq) as brent:
            tmle.TMLEA(*args, link_function_suite=suite, tolerance=1e-10)
            self.assertEqual(brent.call_count, 4)
        self.assertNotIn('estimate_epsilon', suite)  # Caller dictionary unchanged.
        suite['estimate_epsilon'] = unittest.mock.Mock(
            side_effect=estimate_logistic_epsilon)
        tmle.TMLEA(*args, link_function_suite=suite, tolerance=1e-9)
        self.assertEqual(suite['estimate_epsilon'].call_count, 4)
        self.assertEqual(suite['estimate_epsilon'].call_args.kwargs['tolerance'], 1e-9)
        suite['estimate_epsilon'] = estimate_epsilon_bisection
        with patch.object(link_function_suites, 'bisect',
                          wraps=link_function_suites.bisect) as bisection:
            tmle.TMLEA(*args, link_function_suite=suite)
            self.assertEqual(bisection.call_count, 4)

    def test_expanded_bracket_and_custom_tolerance(self):
        Y = np.array([0., 1.])
        epsilon = estimate_epsilon_bisection(3., np.full(2, 20.),
                                            np.array([1., 3.]), expit, 1e-11)
        self.assertAlmostEqual(epsilon, logit(.75) - 20, places=9)
        identity = lambda x: x
        epsilon = estimate_epsilon_bisection(70.,
                                            np.array([1., 2.]),
                                            np.array([1., 3.]), identity)
        self.assertAlmostEqual(epsilon, 15.75, places=7)

    def test_invalid_or_boundary_inputs(self):
        for value in (0., 1.):
            with self.assertRaisesRegex(ValueError, 'finite logistic'):
                estimate_logistic_epsilon(3 * value, np.zeros(3),
                                          np.ones(3), expit)
        with self.assertRaises(ValueError):
            estimate_epsilon_bisection(1., [0, 0], [1, 1], expit, 0)
        with self.assertRaises(ValueError):
            estimate_epsilon_bisection(1., [0, np.inf], [1, 1], expit)
        for k in (-1., 3., np.nan, np.inf, [1.]):
            with self.assertRaises(ValueError):
                estimate_logistic_epsilon(k, [0, 0], [1, 1], expit)

    def test_multiclass_targeting_equations_and_alignment(self):
        rng = np.random.default_rng(42)
        n = 900
        A = rng.choice([2., 5., 9.], size=n)
        L_O = rng.normal(size=(n, 2))
        L_M = rng.normal(size=(n, 1))
        Y = rng.binomial(1, expit(-1 + .15 * A + .2 * L_O[:, 0]))
        A[::5] = np.nan
        L_M[::7] = np.nan
        targets = np.array([9, 2, 5])
        result = tmle.TMLEA(Y, A, L_O, L_M, targets, return_intermediates=True)
        R_L = ~np.isnan(L_M).any(axis=1)
        R = R_L & ~np.isnan(A)
        L = np.column_stack((L_O, L_M))
        updated = result['T_1_updated']
        self.assertEqual(updated.shape, (n, 3))
        self.assertTrue(np.isnan(updated[~R_L]).all())
        self.assertTrue(np.isfinite(updated[R_L & np.isnan(A)]).all())
        np.testing.assert_array_equal(result['a'], targets)
        for j, a in enumerate(targets):
            selected = R & (A == a)
            models = result['models']
            predict = tmle.predict_class_probability
            weights = 1 / (
                predict(models['pi_A'], L[selected], a)
                * predict(models['pi_RA'], L[selected], True)
                * predict(models['pi_RL'], L_O[selected], True)
            )
            residual = np.average(Y[selected] - updated[selected, j], weights=weights)
            self.assertAlmostEqual(residual, 0, places=8)
            np.testing.assert_allclose(
                updated[R_L, j], expit(logit(result['T_1_initial'][R_L, j])
                                      + result['epsilon_1'][j]))

        # Step 5 uses fractional T_1 responses only on R_L == 1, but
        # generates updated T_0 predictions for the entire original sample.
        updated_0 = result['T_0_updated']
        self.assertEqual(updated_0.shape, (n, 3))
        self.assertTrue(np.isfinite(updated_0).all())
        weights_0 = 1 / predict(result['models']['pi_RL'], L_O[R_L], True)
        X_all = np.column_stack((np.ones(n), L_O))
        for j in range(len(targets)):
            residual = np.average(updated[R_L, j] - updated_0[R_L, j],
                                  weights=weights_0)
            self.assertAlmostEqual(residual, 0, places=8)
            offset = logit(result['T_0_initial'][R_L, j])
            reference = sm.GLM(updated[R_L, j], np.ones((R_L.sum(), 1)),
                               offset=offset, freq_weights=weights_0,
                               family=sm.families.Binomial()).fit()
            self.assertAlmostEqual(result['epsilon_0'][j], reference.params[0], places=7)
            expected = expit(logit(result['eta_0'][j].predict(X_all))
                             + reference.params[0])
            np.testing.assert_allclose(updated_0[:, j], expected, atol=1e-8)

        # Step 6 averages all n subjects, preserves target order, and returns
        # only the estimates by default (including a length-one array).
        estimates = tmle.TMLEA(Y, A, L_O, L_M, targets)
        self.assertIsInstance(estimates, np.ndarray)
        self.assertEqual(estimates.shape, (3,))
        np.testing.assert_allclose(estimates, updated_0.mean(axis=0))
        np.testing.assert_allclose(result['estimates'], estimates)
        reordered = tmle.TMLEA(Y, A, L_O, L_M, targets[::-1])
        np.testing.assert_allclose(reordered, estimates[::-1])
        single = tmle.TMLEA(Y, A, L_O, L_M, [targets[0]])
        self.assertEqual(single.shape, (1,))
        np.testing.assert_allclose(single, estimates[:1])

    def test_pi_RL_regresses_all_confounders_observed_on_L_O_for_everyone(self):
        # With q = 2 columns missing separately, R_L must mean "every L_M
        # column observed": a row missing only L_M2 counts as R_L = 0. The
        # model is fitted on all n rows, including rows with A missing, with
        # L_O as the only features.
        rng = np.random.default_rng(17)
        n = 800
        L_O = rng.normal(size=(n, 2))
        L_M = rng.normal(size=(n, 2))
        A = rng.binomial(1, .5, n).astype(float)
        Y = rng.binomial(1, expit(-.3 + .5 * A + .4 * L_O[:, 0]), n).astype(float)
        L_M[rng.random(n) < expit(-1.5 + L_O[:, 0]), 0] = np.nan
        L_M[rng.random(n) < expit(-1.0 - L_O[:, 1]), 1] = np.nan
        # Missing exposures related to L_O, so a fit restricted to observed
        # exposures would give a different model.
        A[rng.random(n) < expit(-1.0 + 1.5 * L_O[:, 0])] = np.nan
        R_L = ~np.isnan(L_M).any(axis=1)
        only_second_missing = ~np.isnan(L_M[:, 0]) & np.isnan(L_M[:, 1])
        self.assertTrue(only_second_missing.any())
        self.assertFalse(R_L[only_second_missing].any())

        result = tmle.TMLEA(Y, A, L_O, L_M, [0, 1], return_intermediates=True)
        fitted = result['models']['pi_RL']
        reference = LogisticRegression(C=np.inf, solver='lbfgs', max_iter=2000).fit(L_O, R_L)
        self.assertEqual(fitted.n_features_in_, L_O.shape[1])
        np.testing.assert_allclose(fitted.predict_proba(L_O), reference.predict_proba(L_O),
                                   rtol=1e-6, atol=1e-8)


if __name__ == '__main__':
    unittest.main()
