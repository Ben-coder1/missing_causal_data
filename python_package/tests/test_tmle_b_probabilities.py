"""Observation-model checks for step 1 of TMLE-B."""

from pathlib import Path
import runpy
import sys
import unittest

import numpy as np

SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC))
from model_dictionaries import AlwaysObserved

tmle_a = runpy.run_path(str(SRC / 'TMLE-A.py'))
tmle_b = runpy.run_path(str(SRC / 'TMLE-B.py'))
fit_pi_RL = tmle_b['fit_pi_RL']


class RecordingClassifier:
    """Record a fitting sample without imposing a particular regression model."""

    def fit(self, X, y):
        self.X_ = X.copy()
        self.y_ = y.copy()
        self.classes_ = np.array([False, True])
        return self

    def predict_proba(self, X):
        probability = self.y_.mean()
        return np.tile([1 - probability, probability], (len(X), 1))


class TMLEBProbabilityTests(unittest.TestCase):
    def test_list_can_mix_names_and_model_objects_in_column_order(self):
        rng = np.random.default_rng(35)
        L_O = rng.normal(size=(200, 1))
        L_M = rng.normal(size=(200, 2))
        L_M[::4, 0] = np.nan
        L_M[::5, 1] = np.nan
        estimator = RecordingClassifier()
        choices = ['logistic', estimator]
        models = fit_pi_RL(L_O, L_M, choices)
        self.assertEqual(len(models), 2)
        self.assertNotIsInstance(models[0], RecordingClassifier)
        self.assertIsInstance(models[1], RecordingClassifier)
        self.assertIsNot(models[1], estimator)
        self.assertFalse(hasattr(estimator, 'classes_'))
        self.assertIs(choices[1], estimator)
        observed_first = ~np.isnan(L_M[:, 0])
        np.testing.assert_array_equal(models[1].X_[:, 0], L_O[observed_first, 0])
        np.testing.assert_array_equal(models[1].y_, ~np.isnan(L_M[observed_first, 1]))

    def test_list_length_must_match_q_even_for_always_observed_stages(self):
        L_O = np.ones((4, 1))
        L_M = np.ones((4, 2))
        for choices in ([], ['logistic'], ['logistic'] * 3):
            with self.subTest(length=len(choices)):
                with self.assertRaisesRegex(ValueError, 'one choice per L_M column'):
                    fit_pi_RL(L_O, L_M, choices)

    def test_single_method_for_arbitrary_number_of_confounders(self):
        rng = np.random.default_rng(23)
        L_O = rng.normal(size=(500, 2))
        for q in (1, 2, 5):
            with self.subTest(q=q):
                L_M = rng.normal(size=(500, q))
                L_M[rng.random(L_M.shape) < .15] = np.nan
                models = fit_pi_RL(L_O, L_M, 'logistic')
                self.assertEqual(len(models), q)
                self.assertEqual(len({id(model) for model in models}), q)
                self.assertTrue(all(hasattr(model, 'classes_') for model in models))

    def test_partial_rows_and_independent_copies_of_supplied_model(self):
        L_O = np.arange(6.)[:, None]
        L_M = np.array([[1., 10., 100.], [np.nan, 20., 200.],
                        [3., np.nan, 300.], [4., 40., np.nan],
                        [np.nan, 50., 500.], [6., 60., 600.]])
        original = L_M.copy()
        estimator = RecordingClassifier()
        models = fit_pi_RL(L_O, L_M, estimator)
        self.assertFalse(hasattr(estimator, 'classes_'))
        self.assertEqual(len({id(model) for model in models}), 3)
        np.testing.assert_array_equal(L_M, original)
        # Later observed values cannot rescue a missing earlier confounder.
        np.testing.assert_array_equal(models[1].X_[:, 0], [0, 2, 3, 5])
        np.testing.assert_array_equal(models[1].y_, [True, False, True, True])
        np.testing.assert_array_equal(models[2].X_[:, 0], [0, 3, 5])
        np.testing.assert_array_equal(models[2].y_, [True, False, True])
        np.testing.assert_array_equal(models[2].X_[:, 1:],
                                      [[1, 10], [4, 40], [6, 60]])

    def test_single_confounder_matches_tmle_a(self):
        rng = np.random.default_rng(31)
        L_O = rng.normal(size=200)
        L_M = rng.normal(size=200)
        L_M[::4] = np.nan
        model_a = tmle_a['fit_pi_RL'](~np.isnan(L_M), L_O[:, None], 'logistic')
        model_b, = fit_pi_RL(L_O, L_M)
        np.testing.assert_allclose(model_b.predict_proba(L_O[:, None]),
                                   model_a.predict_proba(L_O[:, None]))

    def test_always_observed_is_conditional_on_preceding_confounders(self):
        L_O = np.arange(4.)[:, None]
        L_M = np.array([[1., 10.], [np.nan, np.nan], [3., 30.], [4., 40.]])
        models = fit_pi_RL(L_O, L_M, RecordingClassifier())
        self.assertIsInstance(models[1], AlwaysObserved)
        np.testing.assert_array_equal(models[1].predict_proba(np.zeros((3, 2)))[:, 1],
                                      np.ones(3))


if __name__ == '__main__':
    unittest.main()
