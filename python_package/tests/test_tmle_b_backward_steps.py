"""Backward fitting, cumulative weights, and iteration checks for step 4."""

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
from link_function_suites import LOGISTIC_LINK_FUNCTION_SUITE, resolve_regression

tmle_a = runpy.run_path(str(SRC / 'TMLE-A.py'))
tmle_b = runpy.run_path(str(SRC / 'TMLE-B.py'))
TMLEB = tmle_b['TMLEB']


class MeanRegression:
    """Bounded test model with a small nonlinear predictor effect."""

    def __init__(self, tag):
        self.tag = tag

    def fit(self, X, y):
        self.X_ = X.copy()
        self.y_ = y.copy()
        return self

    def predict(self, X):
        return expit(logit(self.y_.mean()) + .05 * np.sin(X[:, 1]))


class ForbiddenProbability:
    def predict_proba(self, X):
        raise AssertionError('A later observation model must not enter this stage.')


class BackwardStepTests(unittest.TestCase):
    def make_data(self, q):
        rng = np.random.default_rng(91)
        n = 500
        A = rng.integers(0, 3, n).astype(float)
        L_O = rng.normal(size=(n, 2))
        L_M = rng.normal(size=(n, q))
        Y = rng.binomial(1, expit(-.3 + .25 * A + .15 * L_O[:, 0]))
        A[::5] = np.nan
        L_M[rng.random(L_M.shape) < .15] = np.nan
        return Y, A, L_O, L_M

    def test_backward_targeting_matches_fractional_offset_glm(self):
        Y, A, L_O, L_M = self.make_data(3)
        C_L = np.column_stack((np.ones(len(Y), dtype=bool),
                               np.logical_and.accumulate(~np.isnan(L_M), axis=1)))
        pi_RL = tmle_b['fit_pi_RL'](L_O, L_M)
        fit_regression = resolve_regression({'regression': 'logistic'}, 'estimate_eta_0')
        for k in (2, 1):
            with self.subTest(k=k):
                selected = C_L[:, k]
                pseudo = expit(.2 + .25 * L_O[:, 0] + .3 * L_M[:, k-1])
                T_k = np.column_stack((pseudo, .15 + .6 * pseudo))
                T_k[~selected] = np.nan
                eta, initial = tmle_b['fit_T_k_minus_1'](
                    T_k, L_O, L_M, C_L, k, fit_regression,
                )
                # Only the first k observation models should be evaluated.
                models = {'pi_RL': pi_RL[:k] + [ForbiddenProbability()] * (3-k)}
                nu, updated, diagnostics = tmle_b['target_T_k_minus_1'](
                    T_k, initial, eta, L_O, L_M, C_L, k, models,
                    LOGISTIC_LINK_FUNCTION_SUITE, tolerance=1e-10,
                )
                denominator = np.ones(selected.sum())
                for h in range(k):
                    X = np.column_stack((L_O[selected], L_M[selected, :h]))
                    denominator *= pi_RL[h].predict_proba(X)[:, 1]
                weights = 1 / denominator
                self.assertTrue(np.isnan(initial[~selected]).all())
                self.assertTrue(np.isfinite(updated[C_L[:, k-1]]).all())
                self.assertTrue(np.isnan(updated[~C_L[:, k-1]]).all())
                for j in range(2):
                    fit = sm.GLM(
                        T_k[selected, j], np.ones((selected.sum(), 1)),
                        family=sm.families.Binomial(), offset=logit(initial[selected, j]),
                        freq_weights=weights,
                    ).fit()
                    self.assertAlmostEqual(nu[j], fit.params[0], places=7)
                    residual = np.sum(weights * (T_k[selected, j] - updated[selected, j]))
                    self.assertLess(abs(residual / weights.sum()), 1e-8)
                    self.assertTrue(diagnostics[j]['converged'])

    def test_loop_alternates_stages_and_accepts_mixed_estimators(self):
        Y, A, L_O, L_M = self.make_data(3)
        initial_model = MeanRegression('initial')
        stage_zero = MeanRegression('zero')

        def fit_stage_two(X, y):
            return MeanRegression('two').fit(X, y)

        choices = [stage_zero, 'logistic', fit_stage_two]
        suite = dict(LOGISTIC_LINK_FUNCTION_SUITE,
                     estimate_eta_1=initial_model, estimate_eta_0=choices)
        events = []
        updated = {}
        fitted = {}
        initial_target = tmle_b['target_T_q']
        fit_a = tmle_b['fit_T_k_minus_1']
        target_b = tmle_b['target_T_k_minus_1']

        def capture_initial(*args, **kwargs):
            result = initial_target(*args, **kwargs)
            updated[3] = result[1].copy()
            return result

        def capture_a(T_k, lo, lm, masks, k, regression):
            events.append(('A', k))
            np.testing.assert_allclose(T_k, updated[k], equal_nan=True)
            result = fit_a(T_k, lo, lm, masks, k, regression)
            fitted[k-1] = result[0]
            # A must retain only the previous k-1 confounders in its features.
            for model in result[0]:
                if isinstance(model, MeanRegression):
                    self.assertEqual(model.X_.shape, (masks[:, k].sum(), 1 + lo.shape[1] + k-1))
            return result

        def capture_b(*args, **kwargs):
            k = args[6]
            events.append(('B', k))
            result = target_b(*args, **kwargs)
            updated[k-1] = result[1].copy()
            self.assertTrue(np.isfinite(result[1][args[5][:, k-1]]).all())
            return result

        with patch.dict(TMLEB.__globals__, {
            'target_T_q': capture_initial, 'fit_T_k_minus_1': capture_a,
            'target_T_k_minus_1': capture_b,
        }):
            TMLEB(Y, A, L_O, L_M, [2, 0], link_function_suite=suite)
        self.assertEqual(events, [('A', 3), ('B', 3), ('A', 2), ('B', 2), ('A', 1), ('B', 1)])
        self.assertTrue(np.isfinite(updated[0]).all())
        self.assertTrue(all(model.tag == 'two' for model in fitted[2]))
        self.assertTrue(all(model.tag == 'zero' for model in fitted[0]))
        self.assertEqual(len({id(model) for stage in fitted.values() for model in stage}), 6)
        self.assertFalse(hasattr(initial_model, 'y_'))
        self.assertFalse(hasattr(stage_zero, 'y_'))
        self.assertIs(suite['estimate_eta_0'], choices)

    def test_one_confounder_matches_complete_tmle_a_predictions(self):
        Y, A, L_O, L_M = self.make_data(1)
        expected = tmle_a['TMLEA'](Y, A, L_O, L_M, [2, 0], return_intermediates=True)
        actual = TMLEB(Y, A, L_O, L_M, [2, 0], return_intermediates=True)
        np.testing.assert_allclose(actual['nu_backward'][0], expected['epsilon_0'], atol=1e-9)
        np.testing.assert_allclose(actual['T_0_updated'], expected['T_0_updated'], atol=1e-9)
        np.testing.assert_allclose(actual['estimates'], expected['estimates'], atol=1e-9)

    def test_final_estimates_and_stage_outputs_preserve_target_order(self):
        Y, A, L_O, L_M = self.make_data(3)
        targets = np.array([2, 0])
        result = TMLEB(Y, A, L_O, L_M, targets, return_intermediates=True)
        estimates = TMLEB(Y, A, L_O, L_M, targets)
        reversed_estimates = TMLEB(Y, A, L_O, L_M, targets[::-1])
        self.assertEqual(estimates.shape, (2,))
        np.testing.assert_allclose(estimates, result['T_0_updated'].mean(axis=0))
        np.testing.assert_allclose(estimates, result['estimates'])
        np.testing.assert_allclose(reversed_estimates, estimates[::-1])
        self.assertTrue(np.isfinite(result['T_0_updated']).all())
        self.assertEqual(set(result['T_updated']), {0, 1, 2, 3})
        self.assertEqual(set(result['T_initial']), {0, 1, 2, 3})
        self.assertEqual(set(result['eta_backward']), {0, 1, 2})
        self.assertEqual(set(result['nu_backward']), {0, 1, 2})
        self.assertEqual(set(result['targeting_diagnostics']['step_4']), {0, 1, 2})
        self.assertFalse(np.shares_memory(result['a'], targets))
        for r in range(3):
            initial_rows = ~np.isnan(L_M[:, :r+1]).any(axis=1)
            updated_rows = ~np.isnan(L_M[:, :r]).any(axis=1)
            self.assertTrue(np.isfinite(result['T_initial'][r][initial_rows]).all())
            self.assertTrue(np.isnan(result['T_initial'][r][~initial_rows]).all())
            self.assertTrue(np.isfinite(result['T_updated'][r][updated_rows]).all())
            self.assertTrue(np.isnan(result['T_updated'][r][~updated_rows]).all())
            self.assertEqual(len(result['link_function_suite']['estimate_eta_0']), 3)
            self.assertTrue(all(d['converged'] for d in result['targeting_diagnostics']['step_4'][r]))

    def test_no_partially_observed_confounders_skips_backward_stages(self):
        Y, A, L_O, L_M = self.make_data(0)
        result = TMLEB(Y, A, L_O, L_M, [2, 0], return_intermediates=True)
        self.assertEqual(result['eta_backward'], {})
        self.assertEqual(result['nu_backward'], {})
        self.assertEqual(result['targeting_diagnostics']['step_4'], {})
        self.assertEqual(result['models']['pi_RL'], [])
        np.testing.assert_allclose(result['estimates'], result['T_q_updated'].mean(axis=0))

    def test_shared_estimator_and_incorrect_backward_list_length(self):
        Y, A, L_O, L_M = self.make_data(2)
        shared = MeanRegression('shared')
        suite = dict(LOGISTIC_LINK_FUNCTION_SUITE, regression=shared)
        # One shared choice also supplies the initial outcome regression.
        TMLEB(Y, A, L_O, L_M, [2, 0], link_function_suite=suite)
        self.assertFalse(hasattr(shared, 'y_'))
        for length in (0, 1, 3):
            with self.subTest(length=length):
                bad_suite = dict(LOGISTIC_LINK_FUNCTION_SUITE, estimate_eta_0=['logistic'] * length)
                with self.assertRaisesRegex(ValueError, 'one choice per backward stage'):
                    TMLEB(Y, A, L_O, L_M, [2, 0], link_function_suite=bad_suite)


if __name__ == '__main__':
    unittest.main()
