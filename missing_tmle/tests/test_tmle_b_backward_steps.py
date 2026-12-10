"""Backward fitting, cumulative weights, and iteration checks for step 4."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import expit, logit
import statsmodels.api as sm

SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC))
from missing_tmle.link_function_suites import LOGISTIC_LINK_FUNCTION_SUITE, resolve_regression

from missing_tmle import tmle_a  # noqa: E402
from missing_tmle import tmle_b  # noqa: E402
TMLEB = tmle_b.TMLEB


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
    def make_data(self, n_missing_confounders):
        rng = np.random.default_rng(91)
        n = 500
        exposure = rng.integers(0, 3, n).astype(float)
        observed_confounders = rng.normal(size=(n, 2))
        missing_confounders = rng.normal(size=(n, n_missing_confounders))
        outcome = rng.binomial(1, expit(-.3 + .25 * exposure + .15 * observed_confounders[:, 0]))
        exposure[::5] = np.nan
        missing_confounders[rng.random(missing_confounders.shape) < .15] = np.nan
        return outcome, exposure, observed_confounders, missing_confounders

    def test_backward_targeting_matches_fractional_offset_glm(self):
        outcome, exposure, observed_confounders, missing_confounders = self.make_data(3)
        observed_through_stage = np.column_stack(
            (
                np.ones(len(outcome), dtype=bool),
                np.logical_and.accumulate(~np.isnan(missing_confounders), axis=1),
            )
        )
        confounder_observed_probability = tmle_b.fit_confounder_observed_models(
            observed_confounders, missing_confounders
        )
        fit_regression = resolve_regression({'regression': 'logistic'}, 'estimate_backward_model')
        for stage in (2, 1):
            with self.subTest(stage=stage):
                selected = observed_through_stage[:, stage]
                pseudo = expit(
                    0.2
                    + 0.25 * observed_confounders[:, 0]
                    + 0.3 * missing_confounders[:, stage - 1]
                )
                targeted_current_stage = np.column_stack((pseudo, .15 + .6 * pseudo))
                targeted_current_stage[~selected] = np.nan
                previous_stage_models, initial = tmle_b.fit_previous_stage(
                    targeted_current_stage, observed_confounders, missing_confounders,
                    observed_through_stage, stage,
                    fit_regression,
                )
                # Only the first k observation models should be evaluated.
                models = {
                    'confounder_observed': confounder_observed_probability[:stage]
                    + [ForbiddenProbability()] * (3 - stage)
                }
                previous_stage_fluctuation, updated, diagnostics = tmle_b.target_previous_stage(
                    targeted_current_stage, initial, previous_stage_models, observed_confounders,
                    missing_confounders,
                    observed_through_stage, stage, models,
                    LOGISTIC_LINK_FUNCTION_SUITE, tolerance=1e-10,
                )
                denominator = np.ones(selected.sum())
                for earlier_stage in range(stage):
                    X = np.column_stack((observed_confounders[selected],
                                         missing_confounders[selected, :earlier_stage]))
                    denominator *= confounder_observed_probability[earlier_stage].predict_proba(X)[
                        :, 1
                    ]
                weights = 1 / denominator
                self.assertTrue(np.isnan(initial[~selected]).all())
                self.assertTrue(np.isfinite(updated[observed_through_stage[:, stage-1]]).all())
                self.assertTrue(np.isnan(updated[~observed_through_stage[:, stage-1]]).all())
                for target_index in range(2):
                    fit = sm.GLM(
                        targeted_current_stage[selected, target_index],
                        np.ones((selected.sum(), 1)),
                        family=sm.families.Binomial(),
                        offset=logit(initial[selected, target_index]),
                        freq_weights=weights,
                    ).fit()
                    self.assertAlmostEqual(previous_stage_fluctuation[target_index], fit.params[0],
                                           places=7)
                    residual = np.sum(
                        weights
                        * (
                            targeted_current_stage[selected, target_index]
                            - updated[selected, target_index]
                        )
                    )
                    self.assertLess(abs(residual / weights.sum()), 1e-8)
                    self.assertTrue(diagnostics[target_index]['converged'])

    def test_loop_alternates_stages_and_accepts_mixed_estimators(self):
        outcome, exposure, observed_confounders, missing_confounders = self.make_data(3)
        initial_model = MeanRegression('initial')
        stage_zero = MeanRegression('zero')

        def fit_stage_two(X, y):
            return MeanRegression('two').fit(X, y)

        choices = [stage_zero, 'logistic', fit_stage_two]
        suite = dict(LOGISTIC_LINK_FUNCTION_SUITE,
                     estimate_outcome_model=initial_model, estimate_backward_model=choices)
        events = []
        updated = {}
        fitted = {}
        initial_target = tmle_b.target_outcome_predictions
        fit_a = tmle_b.fit_previous_stage
        target_b = tmle_b.target_previous_stage

        def capture_initial(*args, **kwargs):
            result = initial_target(*args, **kwargs)
            updated[3] = result[1].copy()
            return result

        def capture_a(targeted_current_stage, observed_confounders, missing_confounders,
                      observed_through_stage, stage, regression):
            events.append(('A', stage))
            np.testing.assert_allclose(targeted_current_stage, updated[stage], equal_nan=True)
            result = fit_a(targeted_current_stage, observed_confounders, missing_confounders,
                           observed_through_stage, stage, regression)
            fitted[stage-1] = result[0]
            # Step A must retain only the previous k-1 confounders in its features.
            for model in result[0]:
                if isinstance(model, MeanRegression):
                    self.assertEqual(model.X_.shape,
                                     (observed_through_stage[:, stage].sum(),
                                      1 + observed_confounders.shape[1] + stage-1))
            return result

        def capture_b(*args, **kwargs):
            stage = args[6]
            events.append(('B', stage))
            result = target_b(*args, **kwargs)
            updated[stage-1] = result[1].copy()
            self.assertTrue(np.isfinite(result[1][args[5][:, stage-1]]).all())
            return result

        with patch.dict(TMLEB.__globals__, {
            'target_outcome_predictions': capture_initial, 'fit_previous_stage': capture_a,
            'target_previous_stage': capture_b,
        }):
            TMLEB(outcome, exposure, observed_confounders, missing_confounders, [2, 0],
                  link_function_suite=suite)
        self.assertEqual(events, [('A', 3), ('B', 3), ('A', 2), ('B', 2), ('A', 1), ('B', 1)])
        self.assertTrue(np.isfinite(updated[0]).all())
        self.assertTrue(all(model.tag == 'two' for model in fitted[2]))
        self.assertTrue(all(model.tag == 'zero' for model in fitted[0]))
        self.assertEqual(len({id(model) for stage in fitted.values() for model in stage}), 6)
        self.assertFalse(hasattr(initial_model, 'y_'))
        self.assertFalse(hasattr(stage_zero, 'y_'))
        self.assertIs(suite['estimate_backward_model'], choices)

    def test_one_confounder_matches_complete_tmle_a_predictions(self):
        outcome, exposure, observed_confounders, missing_confounders = self.make_data(1)
        expected = tmle_a.TMLEA(outcome, exposure, observed_confounders, missing_confounders,
                                [2, 0], return_intermediates=True)
        actual = TMLEB(outcome, exposure, observed_confounders, missing_confounders, [2, 0],
                       return_intermediates=True)
        np.testing.assert_allclose(actual['backward_fluctuations'][0],
                                   expected['baseline_fluctuation'], atol=1e-9)
        np.testing.assert_allclose(actual['targeted_baseline_predictions'],
                                   expected['targeted_baseline_predictions'], atol=1e-9)
        np.testing.assert_allclose(actual['estimates'], expected['estimates'], atol=1e-9)

    def test_final_estimates_and_stage_outputs_preserve_target_order(self):
        outcome, exposure, observed_confounders, missing_confounders = self.make_data(3)
        targets = np.array([2, 0])
        result = TMLEB(outcome, exposure, observed_confounders, missing_confounders, targets,
                       return_intermediates=True)
        estimates = TMLEB(outcome, exposure, observed_confounders, missing_confounders, targets)
        reversed_estimates = TMLEB(outcome, exposure, observed_confounders, missing_confounders,
                                   targets[::-1])
        self.assertEqual(estimates.shape, (2,))
        np.testing.assert_allclose(estimates, result['targeted_baseline_predictions'].mean(axis=0))
        np.testing.assert_allclose(estimates, result['estimates'])
        np.testing.assert_allclose(reversed_estimates, estimates[::-1])
        self.assertTrue(np.isfinite(result['targeted_baseline_predictions']).all())
        self.assertEqual(set(result['targeted_stage_predictions']), {0, 1, 2, 3})
        self.assertEqual(set(result['initial_stage_predictions']), {0, 1, 2, 3})
        self.assertEqual(set(result['backward_models']), {0, 1, 2})
        self.assertEqual(set(result['backward_fluctuations']), {0, 1, 2})
        self.assertEqual(set(result['targeting_diagnostics']['step_4']), {0, 1, 2})
        self.assertFalse(np.shares_memory(result['target_exposures'], targets))
        for stage in range(3):
            initial_rows = ~np.isnan(missing_confounders[:, :stage+1]).any(axis=1)
            updated_rows = ~np.isnan(missing_confounders[:, :stage]).any(axis=1)
            self.assertTrue(np.isfinite(result['initial_stage_predictions'][stage][initial_rows]).all())
            self.assertTrue(np.isnan(result['initial_stage_predictions'][stage][~initial_rows]).all())
            self.assertTrue(np.isfinite(result['targeted_stage_predictions'][stage][updated_rows]).all())
            self.assertTrue(np.isnan(result['targeted_stage_predictions'][stage][~updated_rows]).all())
            self.assertEqual(len(result['link_function_suite']['estimate_backward_model']), 3)
            self.assertTrue(all(d['converged'] for d in result['targeting_diagnostics']['step_4'][stage]))

    def test_no_partially_observed_confounders_skips_backward_stages(self):
        outcome, exposure, observed_confounders, missing_confounders = self.make_data(0)
        result = TMLEB(outcome, exposure, observed_confounders, missing_confounders, [2, 0],
                       return_intermediates=True)
        self.assertEqual(result['backward_models'], {})
        self.assertEqual(result['backward_fluctuations'], {})
        self.assertEqual(result['targeting_diagnostics']['step_4'], {})
        self.assertEqual(result['models']['confounder_observed'], [])
        np.testing.assert_allclose(result['estimates'],
                                   result['targeted_outcome_predictions'].mean(axis=0))

    def test_shared_estimator_and_incorrect_backward_list_length(self):
        outcome, exposure, observed_confounders, missing_confounders = self.make_data(2)
        shared = MeanRegression('shared')
        suite = dict(LOGISTIC_LINK_FUNCTION_SUITE, regression=shared)
        # One shared choice also supplies the initial outcome regression.
        TMLEB(outcome, exposure, observed_confounders, missing_confounders, [2, 0],
              link_function_suite=suite)
        self.assertFalse(hasattr(shared, 'y_'))
        for length in (0, 1, 3):
            with self.subTest(length=length):
                bad_suite = dict(LOGISTIC_LINK_FUNCTION_SUITE,
                                 estimate_backward_model=['logistic'] * length)
                with self.assertRaisesRegex(ValueError, 'one choice per backward stage'):
                    TMLEB(outcome, exposure, observed_confounders, missing_confounders, [2, 0],
                          link_function_suite=bad_suite)


if __name__ == '__main__':
    unittest.main()
