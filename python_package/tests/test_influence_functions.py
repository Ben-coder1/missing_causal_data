"""Checks for the efficient influence functions and Wald inference.

Set RUN_SLOW=1 to also run the Monte Carlo check that the influence-function
SE matches the sampling SD of the estimator.
"""

import os
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import expit

SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC))
from missing_tmle.influence_functions import contrast, wald_inference  # noqa: E402
from missing_tmle.probability_helpers import predict_class_probability  # noqa: E402

from missing_tmle.tmle_a import TMLEA  # noqa: E402
from missing_tmle.tmle_b import TMLEB  # noqa: E402


def simulate(n, seed, q=2, joint=False, missing=True):
    """Binary A and Y, continuous L_O, q continuous L_M, MAR-style missingness."""
    rng = np.random.default_rng(seed)
    L_O = rng.normal(size=(n, 2))
    L_M = rng.normal(size=(n, q)) + .5 * L_O[:, :1]
    A = rng.binomial(1, expit(-.2 + .5 * L_O[:, 0] - .4 * L_M[:, 0])).astype(float)
    Y = rng.binomial(1, expit(-.5 + A + .4 * L_O[:, 1] + .5 * L_M.sum(axis=1)))
    if missing:
        if joint:
            observed = rng.random(n) < expit(1.5 + .5 * L_O[:, 0])
            L_M[~observed] = np.nan
        else:
            for k in range(q):
                observed = rng.random(n) < expit(1.5 + .5 * L_O[:, 0] - .2 * k)
                L_M[~observed, k] = np.nan
        L_full = np.column_stack((L_O, np.nan_to_num(L_M)))
        R_A = rng.random(n) < expit(1.5 + .3 * L_full[:, 0])
        A[~R_A] = np.nan
    return Y, A, L_O, L_M


class InfluenceFunctionTests(unittest.TestCase):
    def test_default_return_is_unchanged(self):
        Y, A, L_O, L_M = simulate(800, 1)
        out = TMLEA(Y, A, L_O, L_M, np.array([1]))
        self.assertIsInstance(out, np.ndarray)
        self.assertEqual(out.shape, (1,))

    def test_influence_has_mean_zero_at_the_targeted_fit(self):
        for fit, joint in ((TMLEA, True), (TMLEA, False), (TMLEB, False)):
            Y, A, L_O, L_M = simulate(1500, 2, joint=joint)
            out = fit(Y, A, L_O, L_M, np.array([1, 0]), return_inference=True)
            self.assertEqual(out['influence'].shape, (1500, 2))
            np.testing.assert_allclose(out['influence'].mean(axis=0), 0, atol=1e-7)

    def test_se_and_interval_follow_from_the_influence(self):
        Y, A, L_O, L_M = simulate(1500, 3)
        out = TMLEB(Y, A, L_O, L_M, np.array([1, 0]), return_inference=True, ci_level=.9)
        se = out['influence'].std(axis=0, ddof=1) / np.sqrt(1500)
        np.testing.assert_allclose(out['se'], se)
        np.testing.assert_allclose(out['ci_upper'] - out['estimates'], 1.6448536 * se, rtol=1e-6)
        np.testing.assert_allclose(out['estimates'] - out['ci_lower'], 1.6448536 * se, rtol=1e-6)
        self.assertEqual(out['ci_level'], .9)
        np.testing.assert_array_equal(out['a'], [1, 0])

    def test_intermediates_include_inference(self):
        Y, A, L_O, L_M = simulate(800, 4)
        out = TMLEA(Y, A, L_O, L_M, np.array([1]), return_intermediates=True)
        for key in ('se', 'ci_lower', 'ci_upper', 'influence', 'T_0_updated', 'models'):
            self.assertIn(key, out)

    def test_single_and_multiple_targets_agree(self):
        Y, A, L_O, L_M = simulate(1200, 5)
        for fit in (TMLEA, TMLEB):
            both = fit(Y, A, L_O, L_M, np.array([1, 0]), return_inference=True)
            for j, target in enumerate((1, 0)):
                one = fit(Y, A, L_O, L_M, np.array([target]), return_inference=True)
                np.testing.assert_allclose(one['influence'][:, 0], both['influence'][:, j],
                                           atol=1e-8)

    def test_no_missing_data_gives_the_complete_data_influence(self):
        """D = I(A=a) / pi_A (Y - Q*) + Q* - psi when nothing is missing."""
        Y, A, L_O, L_M = simulate(1500, 6, missing=False)
        out = TMLEA(Y, A, L_O, L_M, np.array([1]), return_intermediates=True)
        L = np.column_stack((L_O, L_M))
        Q = out['T_1_updated'][:, 0]
        pi_A = predict_class_probability(out['models']['pi_A'], L, 1)
        expected = (A == 1) / pi_A * (Y - Q) + Q - out['estimates'][0]
        # T_0 is a regression of Q on L_O, so it differs from Q; the EIF terms
        # (Q - T_0) and (T_0 - psi) telescope to Q - psi with pi_RL = 1.
        np.testing.assert_allclose(out['influence'][:, 0], expected, atol=1e-8)

    def test_tmle_b_matches_a_hand_computed_influence(self):
        Y, A, L_O, L_M = simulate(1500, 7, q=2)
        out = TMLEB(Y, A, L_O, L_M, np.array([1]), return_intermediates=True)
        models, T = out['models'], {k: v[:, 0] for k, v in out['T_updated'].items()}
        n = len(Y)
        C1 = ~np.isnan(L_M[:, 0])
        C2 = C1 & ~np.isnan(L_M[:, 1])
        p1 = predict_class_probability(models['pi_RL'][0], L_O, True)
        p2 = np.full(n, np.nan)
        p2[C1] = predict_class_probability(models['pi_RL'][1],
                                           np.column_stack((L_O[C1], L_M[C1, :1])), True)
        D = T[0] - out['estimates'][0]
        D[C1] += (T[1][C1] - T[0][C1]) / p1[C1]
        D[C2] += (T[2][C2] - T[1][C2]) / (p1[C2] * p2[C2])
        treated = C2 & (A == 1)
        L = np.column_stack((L_O, L_M))
        pi_A = predict_class_probability(models['pi_A'], L[treated], 1)
        pi_RA = predict_class_probability(models['pi_RA'], L[treated], True)
        D[treated] += (Y[treated] - T[2][treated]) / (pi_A * pi_RA * p1[treated] * p2[treated])
        np.testing.assert_allclose(out['influence'][:, 0], D, atol=1e-10)

    def test_contrast_uses_the_difference_of_influence_columns(self):
        Y, A, L_O, L_M = simulate(1500, 8)
        out = TMLEA(Y, A, L_O, L_M, np.array([1, 0]), return_inference=True)
        ate = contrast(out, [1, -1])
        difference = out['influence'][:, 0] - out['influence'][:, 1]
        self.assertAlmostEqual(ate['estimates'], out['estimates'][0] - out['estimates'][1])
        self.assertAlmostEqual(ate['se'], difference.std(ddof=1) / np.sqrt(1500))
        self.assertLess(ate['ci_lower'], ate['estimates'])
        with self.assertRaises(ValueError):
            contrast(out, [1, -1, 0])

    def test_invalid_ci_level(self):
        with self.assertRaises(ValueError):
            wald_inference(np.zeros(1), np.zeros((5, 1)), ci_level=1.5)

    @unittest.skipUnless(os.environ.get('RUN_SLOW'), 'set RUN_SLOW=1 for Monte Carlo checks')
    def test_se_matches_monte_carlo_sd(self):
        for fit, joint in ((TMLEA, True), (TMLEB, False)):
            estimates, ses = [], []
            for seed in range(150):
                Y, A, L_O, L_M = simulate(1500, 1000 + seed, joint=joint)
                out = fit(Y, A, L_O, L_M, np.array([1]), return_inference=True)
                estimates.append(out['estimates'][0])
                ses.append(out['se'][0])
            ratio = np.mean(ses) / np.std(estimates, ddof=1)
            self.assertGreater(ratio, .8)
            self.assertLess(ratio, 1.25)


if __name__ == '__main__':
    unittest.main()
