"""Integration test: checks only that each estimator runs end to end.

TMLE-A, TMLE-B and their cross-fitted versions are run with the default pi
models and return_inference=True on simulated data with a missing exposure
and two partially missing confounders. No numerical values are checked.
"""

import sys
import unittest
import warnings
from pathlib import Path

import numpy as np
from scipy.special import expit

SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC))
from missing_tmle import TMLEA, TMLEB, CVTMLEA, CVTMLEB  # noqa: E402

TARGETS = np.array([1, 0])


def make_data(n=500, seed=0):
    """Binary exposure and outcome, two observed_confounders and two missing_confounders columns, exposure and missing_confounders missing at random."""
    rng = np.random.default_rng(seed)
    observed_confounders = rng.normal(size=(n, 2))
    confounder_1 = .5 * observed_confounders[:, 0] + rng.normal(size=n)
    confounder_2 = .4 * confounder_1 - .3 * observed_confounders[:, 1] + rng.normal(size=n)
    exposure = rng.binomial(
        1, expit(0.3 * observed_confounders[:, 0] - 0.4 * confounder_1 + 0.3 * confounder_2)
    ).astype(float)
    outcome = rng.binomial(
        1,
        expit(
            -0.4
            + 0.8 * exposure
            + 0.5 * observed_confounders[:, 1]
            + 0.4 * confounder_1
            - 0.3 * confounder_2
        ),
    ).astype(float)
    observed_1 = rng.random(n) < expit(1.2 + .5 * observed_confounders[:, 0])
    observed_2 = rng.random(n) < expit(1.0 - .6 * confounder_1 + .3 * observed_confounders[:, 1])
    missing_confounders = np.column_stack((np.where(observed_1, confounder_1, np.nan),
                                           np.where(observed_2, confounder_2, np.nan)))
    exposure = np.where(
        rng.random(n) < expit(1.3 - 0.8 * exposure + 0.3 * observed_confounders[:, 1]),
        exposure,
        np.nan,
    )
    return outcome, exposure, observed_confounders, missing_confounders


class TestEstimatorsRun(unittest.TestCase):
    """Each estimator returns finite estimates, SEs and influence of the right shape."""

    @classmethod
    def setUpClass(cls):
        cls.outcome, cls.exposure, cls.observed_confounders, cls.missing_confounders = make_data()
        cls.n = len(cls.outcome)

    def test_data_has_missing_rows(self):
        self.assertTrue(np.isnan(self.exposure).any())
        self.assertTrue(np.isnan(self.missing_confounders).all(axis=1).any())

    def check_runs(self, estimator, **options):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = estimator(self.outcome, self.exposure, self.observed_confounders,
                               self.missing_confounders, target_exposures=TARGETS,
                               return_inference=True, **options)
        self.assertTrue(np.all(np.isfinite(result['estimates'])))
        self.assertTrue(np.all((result['estimates'] >= 0) & (result['estimates'] <= 1)))
        self.assertTrue(np.all(np.isfinite(result['se'])))
        self.assertTrue(np.all(result['se'] > 0))
        self.assertEqual(result['influence'].shape, (self.n, len(TARGETS)))

    def test_tmle_a(self):
        self.check_runs(TMLEA)

    def test_tmle_b(self):
        self.check_runs(TMLEB)

    def test_cv_tmle_a(self):
        self.check_runs(CVTMLEA, random_state=0)

    def test_cv_tmle_b(self):
        self.check_runs(CVTMLEB, random_state=0)

    def test_cv_tmle_b_lookback(self):
        self.check_runs(CVTMLEB, random_state=0, lookback=[1, 2])


if __name__ == '__main__':
    unittest.main()
