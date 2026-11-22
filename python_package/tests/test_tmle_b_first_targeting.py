"""Weighted equation and observation-subset checks for TMLE-B step 3."""

from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import expit, logit
import statsmodels.api as sm

SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC))
from link_function_suites import LOGISTIC_LINK_FUNCTION_SUITE, estimate_epsilon_brent

tmle_a = runpy.run_path(str(SRC / 'TMLE-A.py'))
tmle_b = runpy.run_path(str(SRC / 'TMLE-B.py'))


class ConstantProbability:
    # Reverse class order to check that the observation class is selected by label.
    classes_ = np.array([True, False])

    def __init__(self, probability):
        self.probability = probability

    def predict_proba(self, X):
        return np.tile([self.probability, 1 - self.probability], (len(X), 1))


class FirstTargetingTests(unittest.TestCase):
    def make_case(self, q):
        rng = np.random.default_rng(72)
        n = 600
        L_O = rng.normal(size=(n, 2))
        L_M = rng.normal(size=(n, q))
        A = rng.integers(0, 3, n).astype(float)
        Y = rng.binomial(1, expit(-.3 + .3 * A + .2 * L_O[:, 0]))
        A[::5] = np.nan
        L_M[rng.random(L_M.shape) < .12] = np.nan
        L = np.column_stack((L_O, L_M))
        observed_L = ~np.isnan(L_M).any(axis=1)
        R_A = ~np.isnan(A)
        R = observed_L & R_A
        targets = np.array([2, 0])
        initial = expit(.2 + .1 * L_O[:, :1] + .15 * targets[None, :])
        initial[~observed_L] = np.nan
        models = {
            'pi_A': tmle_b['fit_pi_A'](A, L, R, 'multinomial_logistic'),
            'pi_RA': tmle_b['fit_pi_RA'](R_A, L, observed_L, 'logistic'),
            'pi_RL': tmle_b['fit_pi_RL'](L_O, L_M),
        }
        args = (Y, A, L, L_O, L_M, R, observed_L, targets, models, initial)
        return args

    def test_weighted_equation_matches_offset_glm_and_updates_all_observed_l(self):
        args = self.make_case(4)
        Y, A, L, L_O, L_M, R, observed_L, targets, models, initial = args
        calls = []

        def solver(k, offset, weights, inverse, tolerance=None):
            calls.append(tolerance)
            return estimate_epsilon_brent(k, offset, weights, inverse, tolerance=tolerance)

        suite = dict(LOGISTIC_LINK_FUNCTION_SUITE, estimate_epsilon=solver)
        epsilon, updated, diagnostics = tmle_b['target_T_q'](
            *args, suite, tolerance=1e-10, residual_tolerance=1e-9,
        )
        self.assertEqual(calls, [1e-10, 1e-10])
        self.assertEqual(epsilon.shape, (2,))
        self.assertTrue(np.isnan(updated[~observed_L]).all())
        self.assertTrue((observed_L & np.isnan(A)).any())
        for j, a in enumerate(targets):
            selected = R & (A == a)
            exposure_column = list(models['pi_A'].classes_).index(a)
            denominator = models['pi_A'].predict_proba(L[selected])[:, exposure_column]
            denominator *= models['pi_RA'].predict_proba(L[selected])[:, 1]
            for k, model in enumerate(models['pi_RL']):
                X = np.column_stack((L_O[selected], L_M[selected, :k]))
                denominator *= model.predict_proba(X)[:, 1]
            weights = 1 / denominator
            fit = sm.GLM(
                Y[selected], np.ones((selected.sum(), 1)),
                family=sm.families.Binomial(), offset=logit(initial[selected, j]),
                freq_weights=weights,
            ).fit()
            self.assertAlmostEqual(epsilon[j], fit.params[0], places=7)
            residual = np.sum(weights * (Y[selected] - updated[selected, j])) / weights.sum()
            self.assertLess(abs(residual), 1e-9)
            np.testing.assert_allclose(
                updated[observed_L, j], expit(logit(initial[observed_L, j]) + epsilon[j]),
            )
            self.assertTrue(diagnostics[j]['converged'])

    def test_one_confounder_matches_tmle_a_first_targeting(self):
        args = self.make_case(1)
        Y, A, L, L_O, L_M, R, observed_L, targets, models, initial = args
        expected = tmle_a['target_T_1'](
            Y, A, L, L_O, R, observed_L, targets,
            dict(models, pi_RL=models['pi_RL'][0]), initial, LOGISTIC_LINK_FUNCTION_SUITE,
        )
        actual = tmle_b['target_T_q'](*args, LOGISTIC_LINK_FUNCTION_SUITE)
        np.testing.assert_allclose(actual[0], expected[0])
        np.testing.assert_allclose(actual[1], expected[1], equal_nan=True)

    def test_probability_and_numerical_failures_are_reported(self):
        args = self.make_case(1)
        models = args[-2]
        for probability in (0, np.nan, 1.1):
            with self.subTest(probability=probability):
                models['pi_RL'] = [ConstantProbability(probability)]
                with self.assertRaisesRegex(ValueError, 'probabilities in'):
                    tmle_b['target_T_q'](*args, LOGISTIC_LINK_FUNCTION_SUITE)
        models['pi_RA'] = ConstantProbability(1e-200)
        for probability, message in ((1e-200, 'underflowed'), (1e-110, 'overflowed')):
            with self.subTest(probability=probability):
                models['pi_RL'] = [ConstantProbability(probability)]
                with self.assertRaisesRegex(ValueError, message):
                    tmle_b['target_T_q'](*args, LOGISTIC_LINK_FUNCTION_SUITE)

        args = self.make_case(1)
        bad_suite = dict(LOGISTIC_LINK_FUNCTION_SUITE, estimate_epsilon=lambda *a, **kw: 100.)
        with self.assertRaisesRegex(RuntimeError, 'weighted-mean error'):
            tmle_b['target_T_q'](*args, bad_suite)
        # An invalid prediction outside the epsilon fitting sample is still rejected.
        observed_missing_a = args[6] & np.isnan(args[1])
        args[-1][np.flatnonzero(observed_missing_a)[0], 0] = 0
        with np.errstate(divide='ignore'):
            with self.assertRaisesRegex(ValueError, 'finite link values'):
                tmle_b['target_T_q'](*args, LOGISTIC_LINK_FUNCTION_SUITE)

    def test_main_function_runs_first_targeting(self):
        args = self.make_case(3)
        Y, A, L, L_O, L_M, R, observed_L, targets, models, initial = args
        results = []
        target = tmle_b['target_T_q']

        def capture_target(*a, **kw):
            result = target(*a, **kw)
            results.append(result)
            return result

        with patch.dict(tmle_b['TMLEB'].__globals__, {'target_T_q': capture_target}):
            tmle_b['TMLEB'](Y, A, L_O, L_M, targets)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0].shape, (len(targets),))
        self.assertTrue(np.isfinite(results[0][1][observed_L]).all())


if __name__ == '__main__':
    unittest.main()
