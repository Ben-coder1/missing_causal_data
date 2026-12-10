"""Checks for the default probability models in model_dictionaries."""

from pathlib import Path
import sys
import unittest
import warnings

import numpy as np
import statsmodels.api as sm

SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC))
from missing_tmle.model_dictionaries import ESTIMATORS  # noqa: E402


class DefaultPiModelTests(unittest.TestCase):
    def test_default_logistic_is_unpenalized_and_warning_free(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(500, 2))
        y = rng.random(500) < 1 / (1 + np.exp(-(0.3 + X @ [0.8, -0.5])))
        # Only the two logistic defaults are checked against the logistic MLE;
        # other names may be added to ESTIMATORS later.
        for name in ('multinomial_logistic', 'logistic'):
            with warnings.catch_warnings():
                warnings.simplefilter('error', FutureWarning)
                model = ESTIMATORS[name]().fit(X, y)
            mle = sm.Logit(y.astype(float), sm.add_constant(X)).fit(disp=0).params
            np.testing.assert_allclose(
                np.r_[model.intercept_, model.coef_.ravel()], mle, atol=1e-3)


if __name__ == '__main__':
    unittest.main()
