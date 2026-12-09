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
    """Binary A and Y, two L_O and two L_M columns, A and L_M missing at random."""
    rng = np.random.default_rng(seed)
    L_O = rng.normal(size=(n, 2))
    L_M1 = .5 * L_O[:, 0] + rng.normal(size=n)
    L_M2 = .4 * L_M1 - .3 * L_O[:, 1] + rng.normal(size=n)
    A = rng.binomial(1, expit(.3 * L_O[:, 0] - .4 * L_M1 + .3 * L_M2)).astype(float)
    Y = rng.binomial(1, expit(-.4 + .8 * A + .5 * L_O[:, 1] + .4 * L_M1 - .3 * L_M2)).astype(float)
    observed_1 = rng.random(n) < expit(1.2 + .5 * L_O[:, 0])
    observed_2 = rng.random(n) < expit(1.0 - .6 * L_M1 + .3 * L_O[:, 1])
    L_M = np.column_stack((np.where(observed_1, L_M1, np.nan), np.where(observed_2, L_M2, np.nan)))
    A = np.where(rng.random(n) < expit(1.3 - .8 * A + .3 * L_O[:, 1]), A, np.nan)
    return Y, A, L_O, L_M


class TestEstimatorsRun(unittest.TestCase):
    """Each estimator returns finite estimates, SEs and influence of the right shape."""

    @classmethod
    def setUpClass(cls):
        cls.Y, cls.A, cls.L_O, cls.L_M = make_data()
        cls.n = len(cls.Y)

    def test_data_has_missing_rows(self):
        self.assertTrue(np.isnan(self.A).any())
        self.assertTrue(np.isnan(self.L_M).all(axis=1).any())

    def check_runs(self, estimator, **options):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = estimator(self.Y, self.A, self.L_O, self.L_M, a=TARGETS,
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
