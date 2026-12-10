"""Weighted equation and observation-subset checks for TMLE-B step 3."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import expit, logit
import statsmodels.api as sm

SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC))
from missing_tmle.link_function_suites import (
    LOGISTIC_LINK_FUNCTION_SUITE,
    estimate_fluctuation_brent,
)

from missing_tmle import tmle_a  # noqa: E402
from missing_tmle import tmle_b  # noqa: E402


class ConstantProbability:
    # Reverse class order to check that the observation class is selected by label.
    classes_ = np.array([True, False])

    def __init__(self, probability):
        self.probability = probability

    def predict_proba(self, X):
        return np.tile([self.probability, 1 - self.probability], (len(X), 1))


class FirstTargetingTests(unittest.TestCase):
    def make_case(self, n_missing_confounders):
        rng = np.random.default_rng(72)
        n = 600
        observed_confounders = rng.normal(size=(n, 2))
        missing_confounders = rng.normal(size=(n, n_missing_confounders))
        exposure = rng.integers(0, 3, n).astype(float)
        outcome = rng.binomial(1, expit(-.3 + .3 * exposure + .2 * observed_confounders[:, 0]))
        exposure[::5] = np.nan
        missing_confounders[rng.random(missing_confounders.shape) < .12] = np.nan
        confounders = np.column_stack((observed_confounders, missing_confounders))
        all_confounders_observed = ~np.isnan(missing_confounders).any(axis=1)
        exposure_observed = ~np.isnan(exposure)
        complete_case = all_confounders_observed & exposure_observed
        targets = np.array([2, 0])
        initial = expit(.2 + .1 * observed_confounders[:, :1] + .15 * targets[None, :])
        initial[~all_confounders_observed] = np.nan
        models = {
            'exposure': tmle_b.fit_exposure_model(exposure, confounders, complete_case,
                                                  'multinomial_logistic'),
            'exposure_observed': tmle_b.fit_exposure_observed_model(exposure_observed, confounders,
                                                                    all_confounders_observed,
                                                                    'logistic'),
            'confounder_observed': tmle_b.fit_confounder_observed_models(observed_confounders,
                                                                         missing_confounders),
        }
        args = (outcome, exposure, confounders, observed_confounders, missing_confounders,
                complete_case, all_confounders_observed, targets, models, initial)
        return args

    def test_weighted_equation_matches_offset_glm_and_updates_all_confounders_observed(self):
        args = self.make_case(4)
        (
            outcome,
            exposure,
            confounders,
            observed_confounders,
            missing_confounders,
            complete_case,
            all_confounders_observed,
            targets,
            models,
            initial,
        ) = args
        calls = []

        def solver(weighted_outcome_sum, offset, weights, inverse, tolerance=None):
            calls.append(tolerance)
            return estimate_fluctuation_brent(weighted_outcome_sum, offset, weights, inverse,
                                              tolerance=tolerance)

        suite = dict(LOGISTIC_LINK_FUNCTION_SUITE, estimate_fluctuation=solver)
        fluctuation, updated, diagnostics = tmle_b.target_outcome_predictions(
            *args, suite, tolerance=1e-10, residual_tolerance=1e-9,
        )
        self.assertEqual(calls, [1e-10, 1e-10])
        self.assertEqual(fluctuation.shape, (2,))
        self.assertTrue(np.isnan(updated[~all_confounders_observed]).all())
        self.assertTrue((all_confounders_observed & np.isnan(exposure)).any())
        for target_index, target_exposure in enumerate(targets):
            selected = complete_case & (exposure == target_exposure)
            exposure_column = list(models['exposure'].classes_).index(target_exposure)
            denominator = models['exposure'].predict_proba(confounders[selected])[:, exposure_column]
            denominator *= models['exposure_observed'].predict_proba(confounders[selected])[:, 1]
            for stage, model in enumerate(models['confounder_observed']):
                X = np.column_stack((observed_confounders[selected],
                                     missing_confounders[selected, :stage]))
                denominator *= model.predict_proba(X)[:, 1]
            weights = 1 / denominator
            fit = sm.GLM(
                outcome[selected], np.ones((selected.sum(), 1)),
                family=sm.families.Binomial(), offset=logit(initial[selected, target_index]),
                freq_weights=weights,
            ).fit()
            self.assertAlmostEqual(fluctuation[target_index], fit.params[0], places=7)
            residual = (
                np.sum(weights * (outcome[selected] - updated[selected, target_index]))
                / weights.sum()
            )
            self.assertLess(abs(residual), 1e-9)
            np.testing.assert_allclose(
                updated[all_confounders_observed, target_index],
                expit(
                    logit(initial[all_confounders_observed, target_index])
                    + fluctuation[target_index]
                ),
            )
            self.assertTrue(diagnostics[target_index]['converged'])

    def test_one_confounder_matches_tmle_a_first_targeting(self):
        args = self.make_case(1)
        (
            outcome,
            exposure,
            confounders,
            observed_confounders,
            missing_confounders,
            complete_case,
            all_confounders_observed,
            targets,
            models,
            initial,
        ) = args
        expected = tmle_a.target_outcome_predictions(
            outcome, exposure, confounders, observed_confounders, complete_case,
            all_confounders_observed, targets,
            dict(models, confounder_observed=models['confounder_observed'][0]), initial,
            LOGISTIC_LINK_FUNCTION_SUITE,
        )
        actual = tmle_b.target_outcome_predictions(*args, LOGISTIC_LINK_FUNCTION_SUITE)
        np.testing.assert_allclose(actual[0], expected[0])
        np.testing.assert_allclose(actual[1], expected[1], equal_nan=True)

    def test_probability_and_numerical_failures_are_reported(self):
        args = self.make_case(1)
        models = args[-2]
        for probability in (0, np.nan, 1.1):
            with self.subTest(probability=probability):
                models['confounder_observed'] = [ConstantProbability(probability)]
                with self.assertRaisesRegex(ValueError, 'probabilities in'):
                    tmle_b.target_outcome_predictions(*args, LOGISTIC_LINK_FUNCTION_SUITE)
        models['exposure_observed'] = ConstantProbability(1e-200)
        for probability, message in ((1e-200, 'underflowed'), (1e-110, 'overflowed')):
            with self.subTest(probability=probability):
                models['confounder_observed'] = [ConstantProbability(probability)]
                with self.assertRaisesRegex(ValueError, message):
                    tmle_b.target_outcome_predictions(*args, LOGISTIC_LINK_FUNCTION_SUITE)

        args = self.make_case(1)
        bad_suite = dict(LOGISTIC_LINK_FUNCTION_SUITE, estimate_fluctuation=lambda *args,
                         **kw: 100.)
        with self.assertRaisesRegex(RuntimeError, 'weighted-mean error'):
            tmle_b.target_outcome_predictions(*args, bad_suite)
        # An invalid prediction outside the fluctuation fitting sample is still rejected.
        observed_missing_a = args[6] & np.isnan(args[1])
        args[-1][np.flatnonzero(observed_missing_a)[0], 0] = 0
        with np.errstate(divide='ignore'):
            with self.assertRaisesRegex(ValueError, 'finite link values'):
                tmle_b.target_outcome_predictions(*args, LOGISTIC_LINK_FUNCTION_SUITE)

    def test_main_function_runs_first_targeting(self):
        args = self.make_case(3)
        (
            outcome,
            exposure,
            confounders,
            observed_confounders,
            missing_confounders,
            complete_case,
            all_confounders_observed,
            targets,
            models,
            initial,
        ) = args
        results = []
        target = tmle_b.target_outcome_predictions

        def capture_target(*target_exposures, **kw):
            result = target(*target_exposures, **kw)
            results.append(result)
            return result

        with patch.dict(tmle_b.TMLEB.__globals__, {'target_outcome_predictions': capture_target}):
            tmle_b.TMLEB(outcome, exposure, observed_confounders, missing_confounders, targets)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0].shape, (len(targets),))
        self.assertTrue(np.isfinite(results[0][1][all_confounders_observed]).all())


if __name__ == '__main__':
    unittest.main()
