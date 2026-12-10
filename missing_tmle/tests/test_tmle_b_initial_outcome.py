"""Initial outcome fitting and eligible predictions for TMLE-B step 2."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.dummy import DummyRegressor

SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC))
from missing_tmle.outcome_helpers import predict_initial_outcome

from missing_tmle.tmle_b import TMLEB  # noqa: E402


class InitialOutcomeTests(unittest.TestCase):
    def make_data(self, n_missing_confounders):
        rng = np.random.default_rng(65)
        n = 500
        exposure = rng.integers(0, 3, n).astype(float)
        observed_confounders = rng.normal(size=(n, 2))
        missing_confounders = rng.normal(size=(n, n_missing_confounders))
        outcome = rng.binomial(1, .5, n)
        exposure[::5] = np.nan
        missing_confounders[::7, :] = np.nan
        return outcome, exposure, observed_confounders, missing_confounders

    def test_default_regression_predicts_for_missing_exposures_at_any_n_missing_confounders(self):
        for n_missing_confounders in (1, 4):
            with self.subTest(n_missing_confounders=n_missing_confounders):
                outcome, exposure, observed_confounders, missing_confounders = self.make_data(
                    n_missing_confounders
                )
                predictions = []

                def capture_predictions(*args):
                    result = predict_initial_outcome(*args)
                    predictions.append(result)
                    return result

                with patch.dict(TMLEB.__globals__,
                                {'predict_initial_outcome': capture_predictions}):
                    TMLEB(outcome, exposure, observed_confounders, missing_confounders, [2, 0])
                self.assertEqual(len(predictions), 1)
                initial_outcome_predictions = predictions[0]
                all_confounders_observed = ~np.isnan(missing_confounders).any(axis=1)
                self.assertEqual(initial_outcome_predictions.shape, (len(outcome), 2))
                self.assertTrue(
                    np.isnan(initial_outcome_predictions[~all_confounders_observed]).all()
                )
                self.assertTrue(
                    np.isfinite(initial_outcome_predictions[all_confounders_observed]).all()
                )
                self.assertTrue(
                    (
                        (initial_outcome_predictions[all_confounders_observed] > 0)
                        & (initial_outcome_predictions[all_confounders_observed] < 1)
                    ).all()
                )
                self.assertTrue((all_confounders_observed & np.isnan(exposure)).any())
                self.assertTrue(
                    np.isfinite(
                        initial_outcome_predictions[all_confounders_observed & np.isnan(exposure)]
                    ).all()
                )

    def test_stage_override_fits_once_and_preserves_target_order(self):
        outcome, exposure, observed_confounders, missing_confounders = self.make_data(4)
        outcome = outcome.astype(float) + 2
        fits = []
        predictions = []

        class OutcomeModel:
            def predict(self, X):
                return .1 + .2 * X[:, 1]

        def fit_outcome(X, y):
            fits.append((X.copy(), y.copy()))
            return OutcomeModel()

        def unused_shared_regression(X, y):
            raise AssertionError('The stage-specific override must take precedence.')

        def capture_predictions(*args):
            result = predict_initial_outcome(*args)
            predictions.append(result)
            return result

        suite = {
            'regression': unused_shared_regression, 'estimate_outcome_model': fit_outcome,
            'estimate_backward_model': DummyRegressor(),
            'link': lambda x: x, 'inverse_link': lambda x: x,
        }
        with patch.dict(TMLEB.__globals__, {'predict_initial_outcome': capture_predictions}):
            TMLEB(outcome, exposure, observed_confounders, missing_confounders, [2, 0],
                  link_function_suite=suite)
        self.assertEqual(len(fits), 1)
        X, fitted_y = fits[0]
        all_confounders_observed = ~np.isnan(missing_confounders).any(axis=1)
        complete = all_confounders_observed & ~np.isnan(exposure)
        self.assertEqual(X.shape,
                         (complete.sum(),
                          2 + observed_confounders.shape[1] + missing_confounders.shape[1]))
        np.testing.assert_array_equal(X[:, 0], 1)
        np.testing.assert_array_equal(X[:, 1], exposure[complete])
        np.testing.assert_array_equal(X[:, 2:],
                                      np.column_stack((observed_confounders,
                                                       missing_confounders))[complete])
        np.testing.assert_array_equal(fitted_y, outcome[complete])
        np.testing.assert_allclose(predictions[0][all_confounders_observed, 0], .5)
        np.testing.assert_allclose(predictions[0][all_confounders_observed, 1], .1)
        self.assertTrue(np.isnan(predictions[0][~all_confounders_observed]).all())
        self.assertIs(suite['estimate_outcome_model'], fit_outcome)
        self.assertIs(suite['regression'], unused_shared_regression)

    def test_default_outcome_regression_requires_binary_outcome(self):
        outcome, exposure, observed_confounders, missing_confounders = self.make_data(1)
        with self.assertRaisesRegex(ValueError, 'requires binary outcome'):
            TMLEB(outcome + .5, exposure, observed_confounders, missing_confounders, [0, 2])


if __name__ == '__main__':
    unittest.main()
