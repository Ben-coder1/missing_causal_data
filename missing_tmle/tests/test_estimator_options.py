"""Tests of three conveniences shared by TMLEA, TMLEB, CVTMLEA and CVTMLEB:

- outcome_model and baseline_models can be given in estimators instead of link_function_suite,
- a can be a single value,
- probability_bound clips every probability model's probabilities.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression

SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC))
from missing_tmle import (  # noqa: E402
    CVTMLEA, CVTMLEB, LOGISTIC_LINK_FUNCTION_SUITE, TMLEA, TMLEB, FractionalClassifierRegressor,
)
from missing_tmle.probability_helpers import BoundedClassifier  # noqa: E402
from test_integration import make_data  # noqa: E402

ESTIMATORS = {
    'TMLEA': lambda *args, **kw: TMLEA(*args, **kw),
    'TMLEB': lambda *args, **kw: TMLEB(*args, **kw),
    'CVTMLEA': lambda *args, **kw: CVTMLEA(*args, folds=3, random_state=0, **kw),
    'CVTMLEB': lambda *args, **kw: CVTMLEB(*args, folds=3, random_state=0, **kw),
}


class ConstantProbability(ClassifierMixin, BaseEstimator):
    """Predicts probability p for class 1 on every row, whatever it was fit on."""

    def __init__(self, p=0.):
        self.p = p

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        return np.column_stack((np.full(len(X), 1 - self.p), np.full(len(X), self.p)))


class FixedRows(ClassifierMixin, BaseEstimator):
    """Predicts the given rows of probabilities over three classes 0, 1, 2."""

    def __init__(self, rows=None):
        self.rows = rows

    def fit(self, X, y):
        self.classes_ = np.array([0, 1, 2])
        return self

    def predict_proba(self, X):
        return np.asarray(self.rows, dtype=float)


class ReturnsFittedCopy(ClassifierMixin, BaseEstimator):
    """fit leaves itself unfitted and returns a separate fitted model."""

    def fit(self, X, y):
        return ConstantProbability(.3).fit(X, y)

    def predict_proba(self, X):
        raise AssertionError('The object fit returned should be used instead.')


class TestEstimatorOptions(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.data = make_data(n=400, seed=1)

    def test_regressions_in_estimators_match_the_suite(self):
        outcome = FractionalClassifierRegressor(LogisticRegression(C=.5))
        backward = FractionalClassifierRegressor(LogisticRegression(C=2.))
        suite = dict(LOGISTIC_LINK_FUNCTION_SUITE, estimate_outcome_model=outcome,
                     estimate_backward_model=backward)
        for name, fit in ESTIMATORS.items():
            with self.subTest(name):
                via_suite = fit(*self.data, [1, 0], link_function_suite=suite)
                via_estimators = fit(*self.data, [1, 0],
                                     estimators={'outcome': outcome, 'backward': backward})
                np.testing.assert_allclose(via_estimators, via_suite, rtol=1e-12)

    def test_regression_given_twice_or_unknown_key_is_refused(self):
        suite = dict(LOGISTIC_LINK_FUNCTION_SUITE, estimate_outcome_model='logistic')
        for name, fit in ESTIMATORS.items():
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, 'not both'):
                    fit(*self.data, [1], estimators={'outcome': 'logistic'},
                        link_function_suite=suite)
                with self.assertRaisesRegex(ValueError, 'Unknown estimator keys'):
                    fit(*self.data, [1], estimators={'outcome_regression': 'logistic'})

    def test_single_target_value(self):
        for name, fit in ESTIMATORS.items():
            with self.subTest(name):
                single = fit(*self.data, 1, return_inference=True)
                listed = fit(*self.data, [1], return_inference=True)
                self.assertEqual(single['estimates'].shape, (1,))
                np.testing.assert_array_equal(single['estimates'], listed['estimates'])
                np.testing.assert_array_equal(single['se'], listed['se'])
                np.testing.assert_array_equal(single['target_exposures'], [1])

    def test_probability_bound_clips_every_probability_model(self):
        # Each probability model in turn predicts 0, which stops the fit; with
        # probability_bound it becomes exactly the model that predicts the
        # bound. The data have exposure and missing_confounders missing, so every model is fitted.
        bound = .05
        self.assertTrue(np.isnan(self.data[1]).any())
        self.assertTrue(np.isnan(self.data[3]).any())
        for key in ('exposure', 'exposure_observed', 'confounder_observed'):
            for name, fit in ESTIMATORS.items():
                with self.subTest(key=key, estimator=name):
                    with self.assertRaises(ValueError):
                        fit(*self.data, [1], estimators={key: ConstantProbability(0.)})
                    clipped = fit(*self.data, [1], estimators={key: ConstantProbability(0.)},
                                  probability_bound=bound, return_inference=True)
                    # The bound also clips the other (default) probability models, so
                    # the comparison run uses it too; it leaves .05 unchanged.
                    at_bound = fit(*self.data, [1], estimators={key: ConstantProbability(bound)},
                                   probability_bound=bound, return_inference=True)
                    np.testing.assert_allclose(clipped['estimates'], at_bound['estimates'],
                                               rtol=1e-12)
                    np.testing.assert_allclose(clipped['se'], at_bound['se'], rtol=1e-12)

    def test_probability_bound_does_not_hide_invalid_probabilities(self):
        for p in (np.inf, np.nan, 1.5, -.5):
            for name, fit in ESTIMATORS.items():
                with self.subTest(p=p, estimator=name):
                    with self.assertRaisesRegex(ValueError, 'probabilit'):
                        fit(*self.data, [1],
                            estimators={'confounder_observed': ConstantProbability(p)},
                            probability_bound=.05)

    def test_bounded_classifier_renormalizes_more_than_two_classes(self):
        model = BoundedClassifier(FixedRows([[1., 0., 0.], [.5, .5, 0.]]), .05)
        probabilities = model.fit(np.zeros((2, 1)), [0, 1]).predict_proba(
            np.zeros((2, 1)))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.)
        np.testing.assert_allclose(probabilities[0], np.array([.95, .05, .05]) / 1.05)

    def test_bounded_classifier_uses_the_object_fit_returns(self):
        model = BoundedClassifier(ReturnsFittedCopy(), .05).fit(np.zeros((4, 1)), [0, 1, 0, 1])
        self.assertIsInstance(model.estimator_, ConstantProbability)
        np.testing.assert_array_equal(model.classes_, [0, 1])

    def test_probability_bound_leaves_inner_probabilities_alone(self):
        for name, fit in ESTIMATORS.items():
            with self.subTest(name):
                plain = fit(*self.data, [1, 0])
                bounded = fit(*self.data, [1, 0], probability_bound=1e-6)
                np.testing.assert_allclose(bounded, plain, rtol=1e-12)

    def test_probability_bound_must_be_in_range(self):
        for bound in (0, .5, -.1, 'a'):
            with self.subTest(bound=bound):
                with self.assertRaisesRegex(ValueError, 'probability_bound'):
                    TMLEA(*self.data, [1], probability_bound=bound)


if __name__ == '__main__':
    unittest.main()
