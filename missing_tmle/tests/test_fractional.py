"""Checks for FractionalClassifierRegressor."""

from pathlib import Path
import sys
import unittest

import numpy as np
import statsmodels.api as sm
from scipy.special import expit
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC))
from missing_tmle import (  # noqa: E402
    FractionalClassifierRegressor, LOGISTIC_LINK_FUNCTION_SUITE, TMLEA, TMLEB,
)


def fractional_data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    y = np.clip(expit(0.2 + X @ [0.7, -0.4]) + rng.normal(scale=0.1, size=n), 0, 1)
    return X, y


def missing_data(n=800, seed=1):
    rng = np.random.default_rng(seed)
    observed_confounders = rng.normal(size=(n, 2))
    missing_confounders = rng.normal(size=(n, 2))
    exposure = rng.binomial(1,
                            expit(0.3 * observed_confounders[:, 0] - 0.3 * missing_confounders[:, 1])).astype(float)
    outcome = rng.binomial(1,
                           expit(-0.2 + 0.5 * exposure + 0.3 * missing_confounders[:, 0])).astype(float)
    missing_confounders[rng.random(n) < expit(-1.5 + 0.5 * observed_confounders[:, 0]), 0] = np.nan
    missing_confounders[rng.random(n) < expit(-1.5 - 0.5 * observed_confounders[:, 1]), 1] = np.nan
    exposure[rng.random(n) < 0.1] = np.nan
    return outcome, exposure, observed_confounders, missing_confounders


class FractionalClassifierRegressorTests(unittest.TestCase):
    def test_default_matches_binomial_glm(self):
        X, y = fractional_data()
        glm = sm.GLM(y, sm.add_constant(X), family=sm.families.Binomial()).fit()
        model = FractionalClassifierRegressor().fit(X, y)
        np.testing.assert_allclose(model.predict(X), glm.predict(sm.add_constant(X)), atol=1e-4)

    def test_sample_weight_reaches_a_pipeline(self):
        X, y = fractional_data()
        pipe = FractionalClassifierRegressor(
            make_pipeline(StandardScaler(), LogisticRegression(C=np.inf, max_iter=2000)))
        plain = FractionalClassifierRegressor()
        np.testing.assert_allclose(pipe.fit(X, y).predict(X), plain.fit(X, y).predict(X), atol=1e-3)

    def test_flexible_classifier_predicts_inside_the_unit_interval(self):
        X, y = fractional_data()
        model = FractionalClassifierRegressor(HistGradientBoostingClassifier(max_iter=50))
        predictions = model.fit(X, y).predict(X)
        self.assertTrue(np.all((predictions > 0) & (predictions < 1)))

    def test_is_a_scikit_learn_estimator(self):
        model = FractionalClassifierRegressor(LogisticRegression(C=2.0))
        copy = clone(model)
        self.assertEqual(copy.get_params()['classifier'].C, 2.0)
        self.assertFalse(hasattr(copy, 'classifier_'))

    def test_rejects_bad_input(self):
        X, y = fractional_data()
        with self.assertRaisesRegex(ValueError, r'\[0, 1\]'):
            FractionalClassifierRegressor().fit(X, y + 1)
        with self.assertRaisesRegex(ValueError, 'all 0 or all 1'):
            FractionalClassifierRegressor().fit(X, np.ones(len(y)))
        with self.assertRaisesRegex(TypeError, 'sample_weight'):
            FractionalClassifierRegressor(KNeighborsClassifier()).fit(X, y)

    def test_default_reproduces_tmle_estimates(self):
        data = missing_data()
        suite = dict(LOGISTIC_LINK_FUNCTION_SUITE,
                     estimate_backward_model=FractionalClassifierRegressor())
        for method in (TMLEA, TMLEB):
            with self.subTest(method=method.__name__):
                np.testing.assert_allclose(method(*data, [0, 1], link_function_suite=suite),
                                           method(*data, [0, 1]), atol=1e-5)


if __name__ == '__main__':
    unittest.main()
