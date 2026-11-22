"""Initial outcome fitting and eligible predictions for TMLE-B step 2."""

from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.dummy import DummyRegressor

SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC))
from outcome_helpers import predict_T_1_initial

TMLEB = runpy.run_path(str(SRC / 'TMLE-B.py'))['TMLEB']


class InitialOutcomeTests(unittest.TestCase):
    def make_data(self, q):
        rng = np.random.default_rng(65)
        n = 500
        A = rng.integers(0, 3, n).astype(float)
        L_O = rng.normal(size=(n, 2))
        L_M = rng.normal(size=(n, q))
        Y = rng.binomial(1, .5, n)
        A[::5] = np.nan
        L_M[::7, :] = np.nan
        return Y, A, L_O, L_M

    def test_default_regression_predicts_for_missing_exposures_at_any_q(self):
        for q in (1, 4):
            with self.subTest(q=q):
                Y, A, L_O, L_M = self.make_data(q)
                predictions = []

                def capture_predictions(*args):
                    result = predict_T_1_initial(*args)
                    predictions.append(result)
                    return result

                with patch.dict(TMLEB.__globals__, {'predict_T_1_initial': capture_predictions}):
                    TMLEB(Y, A, L_O, L_M, [2, 0])
                self.assertEqual(len(predictions), 1)
                T_q_initial = predictions[0]
                observed_l = ~np.isnan(L_M).any(axis=1)
                self.assertEqual(T_q_initial.shape, (len(Y), 2))
                self.assertTrue(np.isnan(T_q_initial[~observed_l]).all())
                self.assertTrue(np.isfinite(T_q_initial[observed_l]).all())
                self.assertTrue(((T_q_initial[observed_l] > 0)
                                 & (T_q_initial[observed_l] < 1)).all())
                self.assertTrue((observed_l & np.isnan(A)).any())
                self.assertTrue(np.isfinite(T_q_initial[observed_l & np.isnan(A)]).all())

    def test_stage_override_fits_once_and_preserves_target_order(self):
        Y, A, L_O, L_M = self.make_data(4)
        Y = Y.astype(float) + 2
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
            result = predict_T_1_initial(*args)
            predictions.append(result)
            return result

        suite = {
            'regression': unused_shared_regression, 'estimate_eta_1': fit_outcome,
            'estimate_eta_0': DummyRegressor(),
            'g': lambda x: x, 'g_inverse': lambda x: x,
        }
        with patch.dict(TMLEB.__globals__, {'predict_T_1_initial': capture_predictions}):
            TMLEB(Y, A, L_O, L_M, [2, 0], link_function_suite=suite)
        self.assertEqual(len(fits), 1)
        X, fitted_y = fits[0]
        observed_l = ~np.isnan(L_M).any(axis=1)
        complete = observed_l & ~np.isnan(A)
        self.assertEqual(X.shape, (complete.sum(), 2 + L_O.shape[1] + L_M.shape[1]))
        np.testing.assert_array_equal(X[:, 0], 1)
        np.testing.assert_array_equal(X[:, 1], A[complete])
        np.testing.assert_array_equal(X[:, 2:], np.column_stack((L_O, L_M))[complete])
        np.testing.assert_array_equal(fitted_y, Y[complete])
        np.testing.assert_allclose(predictions[0][observed_l, 0], .5)
        np.testing.assert_allclose(predictions[0][observed_l, 1], .1)
        self.assertTrue(np.isnan(predictions[0][~observed_l]).all())
        self.assertIs(suite['estimate_eta_1'], fit_outcome)
        self.assertIs(suite['regression'], unused_shared_regression)

    def test_default_outcome_regression_requires_binary_y(self):
        Y, A, L_O, L_M = self.make_data(1)
        with self.assertRaisesRegex(ValueError, 'requires binary Y'):
            TMLEB(Y + .5, A, L_O, L_M, [0, 2])


if __name__ == '__main__':
    unittest.main()
