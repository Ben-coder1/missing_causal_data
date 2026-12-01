"""Checks for the simulation code. Run from simulations/:
    python3 -m unittest discover -s tests -v
Takes about a minute.
"""

import csv
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import statsmodels.api as sm
from scipy.special import expit

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from dgp import SCENARIOS, TRUTH  # noqa: E402
from dgp.common import generate_covariates, outcome_probability  # noqa: E402
from methods import label, run_method  # noqa: E402
from nuisance import build_models  # noqa: E402
from nuisance.learners import LEARNERS, apply_learner  # noqa: E402
from nuisance.specs import DesignLogisticClassifier, Saturated  # noqa: E402

PSI = TRUTH[1]
LARGE_N = 200_000


def estimate(name, data, spec, rng=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return run_method(name, data, build_models(spec, data.meta), 1, rng)


class TruthTests(unittest.TestCase):
    def test_truth_matches_paper_and_monte_carlo(self):
        self.assertAlmostEqual(PSI, .288, delta=.0005)
        rng = np.random.default_rng(0)
        cov = generate_covariates(rng, 2_000_000)
        p = outcome_probability(1, cov['L_M1'], cov['L_M2'], cov['L_O'])
        y1 = rng.random(p.shape) < p
        self.assertAlmostEqual(y1.mean(), PSI, delta=.002)


class ScenarioTests(unittest.TestCase):
    def test_missingness_rates_and_shapes(self):
        for name, generate in SCENARIOS.items():
            d = generate(np.random.default_rng(1), 100_000)
            with self.subTest(scenario=name):
                self.assertEqual(d.L_O.shape, (d.n, 1))
                self.assertEqual(d.L_M.shape, (d.n, 2))
                self.assertFalse(np.isnan(d.Y).any())
                self.assertTrue(.15 <= 1 - d.R_A.mean() <= .45)
                for rate in 1 - d.R_L.mean(axis=0):
                    self.assertTrue(.15 <= rate <= .45, rate)

    def test_scenario_I_is_simultaneous(self):
        d = SCENARIOS['I'](np.random.default_rng(2), 5000)
        np.testing.assert_array_equal(d.R_A, d.R_L[:, 0])
        np.testing.assert_array_equal(d.R_L[:, 0], d.R_L[:, 1])

    def test_subset_keeps_meta(self):
        d = SCENARIOS['III'](np.random.default_rng(4), 100)
        s = d.subset(np.array([0, 0, 5]))
        self.assertEqual(s.meta, d.meta)
        self.assertEqual(s.n, 3)


class SpecTests(unittest.TestCase):
    def test_saturated_design_spans_all_cells(self):
        cells = np.array(np.meshgrid([0, 1], [0, 1], [0, 1])).reshape(3, -1).T.astype(float)
        Z = np.column_stack((np.ones(8), Saturated()(cells)))
        self.assertEqual(np.linalg.matrix_rank(Z), 8)

    def test_logistic_matches_statsmodels(self):
        rng = np.random.default_rng(5)
        X = rng.integers(0, 2, (3000, 2)).astype(float)
        y = rng.random(3000) < expit(-.5 + X[:, 0] - X[:, 1])
        ours = DesignLogisticClassifier(None).fit(X, y).predict_proba(X)[:, 1]
        ref = sm.GLM(y.astype(float), sm.add_constant(X),
                     family=sm.families.Binomial()).fit().predict(sm.add_constant(X))
        np.testing.assert_allclose(ours, ref, atol=1e-7)


class LargeSampleTests(unittest.TestCase):
    """One seed at n = 200k: consistency and the paper's robustness pattern."""

    @classmethod
    def setUpClass(cls):
        cls.data = {s: SCENARIOS[s](np.random.default_rng(10), LARGE_N)
                    for s in ('I', 'II', 'III')}

    def test_consistent_under_correct_specs(self):
        for s, d in self.data.items():
            for m in ('ICE', 'IPW', 'TMLE'):
                with self.subTest(scenario=s, method=m):
                    self.assertAlmostEqual(estimate(m, d, 'correct')['estimate'], PSI, delta=.005)

    def test_tmle_double_robust(self):
        for s, d in self.data.items():
            for spec in ('misspecified_outcome', 'misspecified_exposure'):
                with self.subTest(scenario=s, spec=spec):
                    self.assertAlmostEqual(estimate('TMLE', d, spec)['estimate'], PSI, delta=.005)

    def test_singly_robust_methods_break_as_in_paper(self):
        # Paper Table 3: ICE bias < 0 under misspecified outcome, IPW bias < 0
        # under misspecified exposure, in every scenario.
        for s, d in self.data.items():
            with self.subTest(scenario=s):
                self.assertLess(estimate('ICE', d, 'misspecified_outcome')['estimate'] - PSI, -.008)
                self.assertLess(estimate('IPW', d, 'misspecified_exposure')['estimate'] - PSI, -.008)

    def test_labels(self):
        self.assertEqual(label('TMLE', 'joint'), 'TMLE-A')
        self.assertEqual(label('ICE', 'B'), 'ICE-B')
        self.assertEqual(label('MI', 'B'), 'MI')


class VariantTests(unittest.TestCase):
    def test_forced_B_variants_on_scenario_II(self):
        # Joint R_L satisfies I_B for either ordering, so B variants also apply.
        d = SCENARIOS['II'](np.random.default_rng(11), LARGE_N)
        for name in ('ICE-B', 'TMLE-B', 'IPW-B'):
            with self.subTest(method=name):
                self.assertAlmostEqual(estimate(name, d, 'correct')['estimate'], PSI, delta=.006)

    def test_unknown_variant_rejected(self):
        d = SCENARIOS['II'](np.random.default_rng(12), 500)
        with self.assertRaises(ValueError):
            estimate('ICE-Z', d, 'correct')


class InfluenceFunctionTests(unittest.TestCase):
    def test_eif_se_matches_empirical_sd(self):
        estimates, ses = [], []
        for rep in range(40):
            d = SCENARIOS['II'](np.random.default_rng(100 + rep), 2500)
            r = estimate('TMLE', d, 'correct')
            estimates.append(r['estimate'])
            ses.append(r['if_se'])
        ratio = np.mean(ses) / np.std(estimates, ddof=1)
        self.assertTrue(.75 < ratio < 1.25, ratio)


class LearnerTests(unittest.TestCase):
    """Step 3: every learner, with and without cross-fitting, on TMLE-A/B."""

    def test_learners_run_including_bootstrap_duplicates(self):
        for s in ('II', 'III'):
            d = SCENARIOS[s](np.random.default_rng(20), 1500)
            boot = np.random.default_rng(21).integers(0, d.n, d.n)
            for learner in LEARNERS[1:]:
                for crossfit in (0, 3):
                    models, data = apply_learner(build_models('correct', d.meta), d, learner, crossfit)
                    for name in ('TMLE', 'IPW'):
                        with self.subTest(scenario=s, learner=learner, crossfit=crossfit, method=name):
                            with warnings.catch_warnings():
                                warnings.simplefilter('ignore')
                                r = run_method(name, data, models)
                                b = run_method(name, data.subset(boot), models)
                            self.assertTrue(0 < r['estimate'] < 1)
                            self.assertTrue(0 < b['estimate'] < 1)

    def test_crossfit_predicts_out_of_fold(self):
        from nuisance.learners import CrossFitClassifier
        rng = np.random.default_rng(22)
        X = np.column_stack((np.arange(400.), rng.integers(0, 2, 400)))
        y = rng.random(400) < .5
        model = CrossFitClassifier(DesignLogisticClassifier(None), 4).fit(X, y)
        p = model.predict_proba(X)
        self.assertEqual(p.shape, (400, 2))
        # Row 0 (fold 0) must be predicted by the model that excluded fold 0.
        expected = model.models_[0].predict_proba(X[:1, 1:])
        np.testing.assert_allclose(p[:1], expected)


class RunnerTests(unittest.TestCase):
    def test_tiny_study_writes_and_resumes(self):
        import run_study
        with tempfile.TemporaryDirectory() as tmp:
            argv = ['--study', 'table3', '--reps', '2', '--boot', '3',
                    '--jobs', '1', '--out', tmp]
            out_dir = run_study.main(argv)
            raw = Path(out_dir) / 'raw.csv'
            with open(raw) as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 3 * 2 * 3 * 5)
            self.assertFalse([r['error'] for r in rows if r['error']])
            self.assertTrue(all(r['boot_ok'] == '3' for r in rows))
            run_study.main(argv)
            with open(raw) as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), len(rows))


if __name__ == '__main__':
    unittest.main()
