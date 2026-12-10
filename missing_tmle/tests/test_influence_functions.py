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
from missing_tmle.link_function_suites import LOGISTIC_LINK_FUNCTION_SUITE  # noqa: E402


def simulate(n, seed, n_missing_confounders=2, joint=False, missing=True):
    """Binary exposure and outcome, continuous observed_confounders, n_missing_confounders continuous missing_confounders, MAR-style missingness."""
    rng = np.random.default_rng(seed)
    observed_confounders = rng.normal(size=(n, 2))
    missing_confounders = rng.normal(size=(n,
                                           n_missing_confounders)) + .5 * observed_confounders[:, :1]
    exposure = rng.binomial(1,
                            expit(-.2 + .5 * observed_confounders[:, 0] - .4 * missing_confounders[:, 0])).astype(float)
    outcome = rng.binomial(1,
                           expit(-.5 + exposure + .4 * observed_confounders[:, 1] + .5 * missing_confounders.sum(axis=1)))
    if missing:
        if joint:
            observed = rng.random(n) < expit(1.5 + .5 * observed_confounders[:, 0])
            missing_confounders[~observed] = np.nan
        else:
            for stage in range(n_missing_confounders):
                observed = rng.random(n) < expit(1.5 + .5 * observed_confounders[:, 0] - .2 * stage)
                missing_confounders[~observed, stage] = np.nan
        confounders_complete = np.column_stack((observed_confounders,
                                                np.nan_to_num(missing_confounders)))
        exposure_observed = rng.random(n) < expit(1.5 + .3 * confounders_complete[:, 0])
        exposure[~exposure_observed] = np.nan
    return outcome, exposure, observed_confounders, missing_confounders


# Worked examples: 8 subjects with fixed nuisance models, so every fluctuation,
# targeted prediction, influence-function value and SE is derived by hand and
# written in as a literal. observed_confounders is a single column of subject ids 1-8; the fixed
# regressions look up their prediction by that id. Every weight within a
# targeting step is equal. Where the initial prediction is also equal on the
# fitting rows, a logistic fluctuation moves it to the mean of the response:
# epsilon = logit(mean) - logit(initial), and other rows' odds are multiplied
# by exp(epsilon). TMLE-B's stage 2 -> 1 step instead starts from unequal
# predictions whose mean already equals that of T_2*, so its nu is 0.
class ConstantProbability:
    """Pi model whose probability of the larger class label (1 or True) is always p."""

    def __init__(self, p):
        self.p = p

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        return np.column_stack((np.full(len(X), 1 - self.p), np.full(len(X), self.p)))


class Constant:
    """Regression that predicts the same mean for every row."""

    def __init__(self, value):
        self.value = value

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.full(len(X), self.value)


class LookUp:
    """Regression that predicts a fixed mean per subject, keyed by the id in X[:, column]."""

    def __init__(self, values, column):
        self.values, self.column = values, column

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.array([self.values[int(i)] for i in X[:, self.column]])


IDS = np.arange(1, 9, dtype=float)
NAN = np.nan


class InfluenceFunctionTests(unittest.TestCase):
    def test_default_return_is_unchanged(self):
        outcome, exposure, observed_confounders, missing_confounders = simulate(800, 1)
        out = TMLEA(outcome, exposure, observed_confounders, missing_confounders, np.array([1]))
        self.assertIsInstance(out, np.ndarray)
        self.assertEqual(out.shape, (1,))

    def test_influence_has_mean_zero_at_the_targeted_fit(self):
        for fit, joint in ((TMLEA, True), (TMLEA, False), (TMLEB, False)):
            outcome, exposure, observed_confounders, missing_confounders = simulate(1500, 2,
                                                                                    joint=joint)
            out = fit(outcome, exposure, observed_confounders, missing_confounders,
                      np.array([1, 0]), return_inference=True)
            self.assertEqual(out['influence'].shape, (1500, 2))
            np.testing.assert_allclose(out['influence'].mean(axis=0), 0, atol=1e-7)

    def test_se_and_interval_follow_from_the_influence(self):
        outcome, exposure, observed_confounders, missing_confounders = simulate(1500, 3)
        out = TMLEB(outcome, exposure, observed_confounders, missing_confounders, np.array([1, 0]),
                    return_inference=True, ci_level=.9)
        se = out['influence'].std(axis=0, ddof=1) / np.sqrt(1500)
        np.testing.assert_allclose(out['se'], se)
        np.testing.assert_allclose(out['ci_upper'] - out['estimates'], 1.6448536 * se, rtol=1e-6)
        np.testing.assert_allclose(out['estimates'] - out['ci_lower'], 1.6448536 * se, rtol=1e-6)
        self.assertEqual(out['ci_level'], .9)
        np.testing.assert_array_equal(out['target_exposures'], [1, 0])

    def test_intermediates_include_inference(self):
        outcome, exposure, observed_confounders, missing_confounders = simulate(800, 4)
        out = TMLEA(outcome, exposure, observed_confounders, missing_confounders, np.array([1]),
                    return_intermediates=True)
        for key in ('se', 'ci_lower', 'ci_upper', 'influence', 'targeted_baseline_predictions',
                    'models'):
            self.assertIn(key, out)

    def test_single_and_multiple_targets_agree(self):
        outcome, exposure, observed_confounders, missing_confounders = simulate(1200, 5)
        for fit in (TMLEA, TMLEB):
            both = fit(outcome, exposure, observed_confounders, missing_confounders,
                       np.array([1, 0]), return_inference=True)
            for target_index, target in enumerate((1, 0)):
                one = fit(outcome, exposure, observed_confounders, missing_confounders,
                          np.array([target]), return_inference=True)
                np.testing.assert_allclose(one['influence'][:, 0],
                                           both['influence'][:, target_index],
                                           atol=1e-8)

    def test_no_missing_data_gives_the_complete_data_influence(self):
        """D = I(exposure=a) / exposure_probability (outcome - Q*) + Q* - psi when nothing is missing."""
        outcome, exposure, observed_confounders, missing_confounders = simulate(1500, 6,
                                                                                missing=False)
        out = TMLEA(outcome, exposure, observed_confounders, missing_confounders, np.array([1]),
                    return_intermediates=True)
        confounders = np.column_stack((observed_confounders, missing_confounders))
        Q = out['targeted_outcome_predictions'][:, 0]
        exposure_probability = predict_class_probability(out['models']['exposure'], confounders, 1)
        expected = (exposure == 1) / exposure_probability * (outcome - Q) + Q - out['estimates'][0]
        # T_0 is a regression of Q on observed_confounders, so it differs from Q; the EIF terms
        # (Q - T_0) and (T_0 - psi) telescope to Q - psi with confounder_observed_probability = 1.
        np.testing.assert_allclose(out['influence'][:, 0], expected, atol=1e-8)

    def test_tmle_b_matches_a_hand_computed_influence(self):
        outcome, exposure, observed_confounders, missing_confounders = simulate(1500, 7,
                                                                                n_missing_confounders=2)
        out = TMLEB(outcome, exposure, observed_confounders, missing_confounders, np.array([1]),
                    return_intermediates=True)
        models, targeted_stage_predictions = out['models'], {stage: fold[:, 0] for stage,
                                                             fold in out['targeted_stage_predictions'].items()}
        n = len(outcome)
        C1 = ~np.isnan(missing_confounders[:, 0])
        C2 = C1 & ~np.isnan(missing_confounders[:, 1])
        p1 = predict_class_probability(models['confounder_observed'][0], observed_confounders, True)
        p2 = np.full(n, np.nan)
        p2[C1] = predict_class_probability(models['confounder_observed'][1],
                                           np.column_stack((observed_confounders[C1],
                                                            missing_confounders[C1, :1])), True)
        D = targeted_stage_predictions[0] - out['estimates'][0]
        D[C1] += (targeted_stage_predictions[1][C1] - targeted_stage_predictions[0][C1]) / p1[C1]
        D[C2] += (targeted_stage_predictions[2][C2] - targeted_stage_predictions[1][C2]) / (p1[C2] * p2[C2])
        treated = C2 & (exposure == 1)
        confounders = np.column_stack((observed_confounders, missing_confounders))
        exposure_probability = predict_class_probability(models['exposure'], confounders[treated],
                                                         1)
        exposure_observed_probability = predict_class_probability(models['exposure_observed'],
                                                                  confounders[treated], True)
        D[treated] += (outcome[treated] - targeted_stage_predictions[2][treated]) / (exposure_probability * exposure_observed_probability * p1[treated] * p2[treated])
        np.testing.assert_allclose(out['influence'][:, 0], D, atol=1e-10)

    def test_contrast_uses_the_difference_of_influence_columns(self):
        outcome, exposure, observed_confounders, missing_confounders = simulate(1500, 8)
        out = TMLEA(outcome, exposure, observed_confounders, missing_confounders, np.array([1, 0]),
                    return_inference=True)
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

    def test_tmle_a_worked_example_by_hand(self):
        #            id:  1  2  3  4  5    6    7    8
        outcome = np.array([1, 1, 1, 0, 0, 1, 1, 0], dtype=float)
        exposure = np.array([1, 1, 1, 1, 0, NAN, 1, NAN])
        missing_confounders = np.array([0, 0, 0, 0, 0, 0, NAN, NAN])
        # all_confounders_observed = ids 1-6; complete cases complete_case = ids 1-5; targeting rows
        # (complete_case, exposure=1) = ids 1-4.
        suite = dict(LOGISTIC_LINK_FUNCTION_SUITE,
                     # outcome_model sees X =
                     # [1, exposure, observed_confounders, missing_confounders]; the
                     # id is column 2.
                     estimate_outcome_model=LookUp({1: .5, 2: .5, 3: .5, 4: .5, 5: .25, 6: .1},
                                                   column=2),
                     estimate_backward_model=Constant(.5))
        estimators = {'exposure': ConstantProbability(.5),
                      'exposure_observed': ConstantProbability(.8),
                      'confounder_observed': ConstantProbability(.5)}
        out = TMLEA(outcome, exposure, IDS, missing_confounders, [1], estimators=estimators,
                    link_function_suite=suite, return_intermediates=True)

        # Step 3: ids 1-4 have T_1 = 0.5 and equal weight 1/(0.5*0.8*0.5) = 5;
        # their outcome mean is 3/4, so T_1* = 0.75 and outcome_fluctuation = logit(3/4) = log 3.
        # Odds times 3 elsewhere on all_confounders_observed: id 5, 0.25 -> 0.5; id 6, 0.1 -> 0.25.
        np.testing.assert_allclose(out['outcome_fluctuation'], [np.log(3)], atol=1e-7)
        np.testing.assert_allclose(out['targeted_outcome_predictions'][:, 0],
                                   [.75, .75, .75, .75, .5, .25, NAN, NAN], atol=1e-7)

        # Steps 4-5: T_0 = 0.5 on ids 1-6, equal weight 1/0.5 = 2; the mean of T_1*
        # there is (4*0.75 + 0.5 + 0.25)/6 = 5/8, so baseline_fluctuation = log(5/3) and
        # T_0* = 5/8 for all 8 subjects. Step 6: psi = 5/8.
        np.testing.assert_allclose(out['baseline_fluctuation'], [np.log(5 / 3)], atol=1e-7)
        np.testing.assert_allclose(out['targeted_baseline_predictions'][:, 0], np.full(8, 5 / 8),
                                   atol=1e-7)
        np.testing.assert_allclose(out['estimates'], [5 / 8], atol=1e-7)

        # Eq. 3: D = 5 (outcome - T_1*) on ids 1-4 + 2 (T_1* - T_0*) on ids 1-6 + (T_0* - psi).
        #   ids 1-3: 5(0.25) + 2(0.125) = 1.5      id 4: 5(-0.75) + 2(0.125) = -3.5
        #   id 5: 2(0.5 - 0.625) = -0.25           id 6: 2(0.25 - 0.625) = -0.75
        #   ids 7-8: 0
        D = np.array([1.5, 1.5, 1.5, -3.5, -.25, -.75, 0, 0])
        np.testing.assert_allclose(out['influence'][:, 0], D, atol=1e-6)
        # Mean 0, sum of squares 19.625 = 157/8, se^2 = (157/8)/7/8 = 157/448.
        np.testing.assert_allclose(out['se'], [np.sqrt(157 / 448)], atol=1e-7)

    def test_tmle_b_worked_example_by_hand(self):
        #            id:  1  2  3  4  5    6    7    8
        outcome = np.array([1, 1, 1, 0, 0, 1, 1, 0], dtype=float)
        exposure = np.array([1, 1, 1, 1, 0, NAN, 1, 0])
        missing_confounders = np.array([[0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, NAN],
                                        [NAN, NAN]])
        # C_1 = ids 1-7, C_2 = ids 1-6; complete cases = ids 1-5; targeting rows = ids 1-4.
        suite = dict(LOGISTIC_LINK_FUNCTION_SUITE,
                     # outcome_model sees X = [1, exposure, observed_confounders, L_M1, L_M2]; the
                     # id is
                     # column 2.
                     estimate_outcome_model=LookUp({1: .5, 2: .5, 3: .5, 4: .5, 5: .25, 6: .1},
                                                   column=2),
                     # Stage 1 regression sees [1, observed_confounders]; stage 2 sees
                     # [1, observed_confounders, L_M1].
                     estimate_backward_model=[Constant(.5),
                                              LookUp({1: .75, 2: .75, 3: .5, 4: .5, 5: .75, 6: .5,
                                                      7: .25},
                                                     column=1)])
        estimators = {'exposure': ConstantProbability(.5),
                      'exposure_observed': ConstantProbability(.5),
                      'confounder_observed': [ConstantProbability(.8), ConstantProbability(.5)]}
        out = TMLEB(outcome, exposure, IDS, missing_confounders, [1], estimators=estimators,
                    link_function_suite=suite, return_intermediates=True)

        # Step 3: weight 1/(0.5*0.5*0.8*0.5) = 10 on ids 1-4, all with T_2 = 0.5 and
        # outcome mean 3/4, so epsilon = log 3 and T_2* = (0.75, 0.75, 0.75, 0.75, 0.5, 0.25)
        # on ids 1-6, exactly as in TMLE-A.
        np.testing.assert_allclose(out['outcome_fluctuation'], [np.log(3)], atol=1e-7)
        np.testing.assert_allclose(out['targeted_stage_predictions'][2][:, 0],
                                   [.75, .75, .75, .75, .5, .25, NAN, NAN], atol=1e-7)

        # Stage 2 -> 1: on ids 1-6 the initial T_1 (.75, .75, .5, .5, .75, .5) already
        # has the same mean as T_2* (3.75/6) under the equal weight 1/(0.8*0.5), so
        # nu_1 = 0 and T_1* is the initial T_1, also on id 7 (0.25).
        np.testing.assert_allclose(out['backward_fluctuations'][1], [0], atol=1e-7)
        np.testing.assert_allclose(out['targeted_stage_predictions'][1][:, 0],
                                   [.75, .75, .5, .5, .75, .5, .25, NAN], atol=1e-7)

        # Stage 1 -> 0: T_0 = 0.5 on ids 1-7 with equal weight 1/0.8; the mean of T_1*
        # there is 4/7, so nu_0 = logit(4/7) = log(4/3) and T_0* = psi = 4/7 for everyone.
        np.testing.assert_allclose(out['backward_fluctuations'][0], [np.log(4 / 3)], atol=1e-7)
        np.testing.assert_allclose(out['targeted_stage_predictions'][0][:, 0], np.full(8, 4 / 7),
                                   atol=1e-7)
        np.testing.assert_allclose(out['estimates'], [4 / 7], atol=1e-7)

        # Eq. 5: D = (T_0* - psi) + 1.25 (T_1* - T_0*) on C_1 + 2.5 (T_2* - T_1*) on C_2
        #          + 10 (outcome - T_2*) on ids 1-4. In units of 1/112:
        #   ids 1-2: 1.25(0.75 - 4/7) = 25/112, + 0, + 2.5 = 280/112 -> 305
        #   id 3:    1.25(0.5 - 4/7) = -10/112, + 2.5(0.25), + 2.5 -> -10 + 70 + 280 = 340
        #   id 4:    -10/112, + 2.5(0.25), + 10(-0.75) -> -10 + 70 - 840 = -780
        #   id 5:    25/112, + 2.5(-0.25) -> 25 - 70 = -45
        #   id 6:    -10/112, + 2.5(-0.25) -> -10 - 70 = -80
        #   id 7:    1.25(0.25 - 4/7) = -45/112        id 8: 0
        D = np.array([305, 305, 340, -780, -45, -80, -45, 0]) / 112
        np.testing.assert_allclose(out['influence'][:, 0], D, atol=1e-6)
        # Mean 0, sum of squares 920500/112^2, se^2 = 920500/(12544*7*8) = 230125/175616.
        np.testing.assert_allclose(out['se'], [np.sqrt(230125 / 175616)], atol=1e-7)

    @unittest.skipUnless(os.environ.get('RUN_SLOW'), 'set RUN_SLOW=1 for Monte Carlo checks')
    def test_se_matches_monte_carlo_sd(self):
        for fit, joint in ((TMLEA, True), (TMLEB, False)):
            estimates, ses = [], []
            for seed in range(150):
                outcome, exposure, observed_confounders, missing_confounders = simulate(1500,
                                                                                        1000 + seed,
                                                                                        joint=joint)
                out = fit(outcome, exposure, observed_confounders, missing_confounders,
                          np.array([1]), return_inference=True)
                estimates.append(out['estimates'][0])
                ses.append(out['se'][0])
            ratio = np.mean(ses) / np.std(estimates, ddof=1)
            self.assertGreater(ratio, .8)
            self.assertLess(ratio, 1.25)


if __name__ == '__main__':
    unittest.main()
