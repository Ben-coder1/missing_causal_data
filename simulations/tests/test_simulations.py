"""Checks for the simulation code. Run from simulations/:
    python3 -m unittest discover -s tests -v
Takes about a minute.
"""

import csv
import json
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

from dgp import PAPER_SCENARIOS, SCENARIOS, TRUTH  # noqa: E402
from dgp.common import generate_covariates, outcome_probability  # noqa: E402
from methods import label, run_method  # noqa: E402
from nuisance import choose_models  # noqa: E402
from nuisance.learners import LEARNERS  # noqa: E402
from nuisance.working_models import DesignLogisticClassifier, Saturated  # noqa: E402

PSI = TRUTH[1]
LARGE_N = 200_000


def estimate(name, data, specs_name, rng=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return run_method(name, data, choose_models(specs_name, data.meta), 1, rng)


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
        for name, generate in PAPER_SCENARIOS.items():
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


class SpecLayoutTests(unittest.TestCase):
    def test_scenario_II_misspecifies_pi_RA_like_the_authors(self):
        X = np.array([[1., 0., 1.], [0., 1., 1.]])  # [L_O, L_M1, L_M2]
        for s, expected in (('I', 7), ('II', 2), ('III', 7)):
            d = SCENARIOS[s](np.random.default_rng(30), 200)
            design = choose_models('misspecified_exposure', d.meta)['pi_RA'].design
            with self.subTest(scenario=s):
                self.assertEqual(design(X).shape[1], expected)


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
            for specs_name in ('misspecified_outcome', 'misspecified_exposure'):
                with self.subTest(scenario=s, spec=specs_name):
                    self.assertAlmostEqual(estimate('TMLE', d, specs_name)['estimate'], PSI, delta=.005)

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
    """Every ML learner on TMLE-A/B."""

    def test_learners_run_including_bootstrap_duplicates(self):
        for s in ('II', 'III'):
            d = SCENARIOS[s](np.random.default_rng(20), 1500)
            boot = np.random.default_rng(21).integers(0, d.n, d.n)
            for learner in LEARNERS[1:]:
                models, data = choose_models('correct', d.meta, learner, 'TMLE'), d
                with self.subTest(scenario=s, learner=learner):
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        r = run_method('TMLE', data, models)
                        b = run_method('TMLE', data.subset(boot), models)
                    self.assertTrue(0 < r['estimate'] < 1)
                    self.assertTrue(0 < b['estimate'] < 1)


class RunnerTests(unittest.TestCase):
    def test_tiny_study_writes_and_resumes(self):
        import run_study
        with tempfile.TemporaryDirectory() as tmp:
            argv = ['--study', 'table3', '--reps', '2', '--boot', '3',
                    '--jobs', '1', '--out', tmp]
            out_dir = run_study.main(argv, summarize=False)
            raw = Path(out_dir) / 'raw.csv'
            with open(raw) as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 3 * 2 * 3 * 5)
            self.assertFalse([r['error'] for r in rows if r['error']])
            self.assertTrue(all(r['boot_ok'] == '3' for r in rows))
            run_study.main(argv, summarize=False)
            with open(raw) as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), len(rows))

    def test_bootstrapping_cv_methods_warns(self):
        import warnings

        import run_study
        with self.assertWarnsRegex(UserWarning, 'Bootstrapping CV-TMLE methods \\(CVTMLE\\)'):
            run_study.warn_cv_bootstrap(['TMLE', 'CVTMLE'], 100)
        for methods, boot in ((['TMLE', 'CVTMLE'], 0), (['TMLE', 'IPW'], 100)):
            with self.subTest(methods=methods, boot=boot), warnings.catch_warnings():
                warnings.simplefilter('error')
                run_study.warn_cv_bootstrap(methods, boot)

    def test_study_sizes_give_one_run_per_n(self):
        import run_study
        from unittest import mock
        study = {'scenarios': ['I'], 'specs': ['correct'], 'methods': ['TMLE'], 'sizes': [300, 400]}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(run_study.STUDIES, tiny=study):
            out = run_study.main(['--study', 'tiny', '--reps', '1', '--boot', '0', '--jobs', '1', '--out', tmp],
                                 summarize=False)
            self.assertEqual([Path(d).name for d in out], ['tiny_r1_b0_n300', 'tiny_r1_b0_n400'])
            self.assertEqual(json.loads((Path(out[0]) / 'settings.json').read_text())['n'], 300)

    def test_run_names_separate_sample_sizes(self):
        import run_study
        names = {run_study.run_name('step4_n', None, 'spec', 500, 0, n)
                 for n in (500, 1000, 2500)}
        self.assertEqual(len(names), 3)

    def _run(self, tmp, *extra):
        import run_study
        return Path(run_study.main(['--study', 'table3', '--reps', '2', '--boot', '0', '--methods',
                                    'CC,IPW', '--jobs', '1', '--out', tmp, *extra],
                                   summarize=False))

    def test_partial_dataset_is_rerun_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = self._run(tmp) / 'raw.csv'
            full = raw.read_text()
            raw.write_text(full[:-30])          # cut the last row short
            self._run(tmp)
            def strip(text):
                return sorted((r['scenario'], r['rep'], r['spec'], r['method'], r['estimate'])
                              for r in csv.DictReader(text.splitlines()))
            self.assertEqual(strip(raw.read_text()), strip(full))

    def test_changed_settings_are_refused(self):
        import run_study
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            run_study.check_settings(out, {'n': 500})
            (out / 'raw.csv').write_text('x\n')
            run_study.check_settings(out, {'n': 500})
            with self.assertRaises(SystemExit):
                run_study.check_settings(out, {'n': 1000})
            (out / 'settings.json').unlink()
            with self.assertRaises(SystemExit):
                run_study.check_settings(out, {'n': 500})

    def _task(self, estimates, boot=10, methods=('IPW',)):
        """One task with run_method replaced by a list of return values."""
        import run_study
        from unittest import mock
        values = iter(estimates)
        with mock.patch.object(run_study, 'run_method',
                               lambda *a: {'estimate': next(values)}):
            return run_study.run_task(('I', 0, 200, boot, ['correct'], list(methods),
                                       ['spec'], 'test', None))[0]

    def test_bootstrap_failures_give_no_interval(self):
        row = self._task([.3, .2, .4] + [np.nan] * 8)
        self.assertEqual((row['boot_ok'], row['boot_failed']), (2, 8))
        self.assertTrue(row['boot_error'])
        self.assertNotIn('boot_se', row)

    def test_nonfinite_point_estimate_is_an_error(self):
        for value in (np.nan, np.inf):
            self.assertTrue(self._task([value], boot=0)['error'])

    def test_method_randomness_ignores_grid_order(self):
        import run_study
        def mi(methods):
            rows = run_study.run_task(('II', 0, 400, 0, ['correct'], methods,
                                       ['spec'], 'test', None))
            return next(r['estimate'] for r in rows if r['method'] == 'MI')
        self.assertEqual(mi(['MI']), mi(['CC', 'MI']))


class SummaryTests(unittest.TestCase):
    def test_old_learner_name_merges_with_new(self):
        from summarize import summarize_frame
        old = self.frame(label='TMLE-A (parametric)', learner='parametric')
        new = self.frame(label='TMLE-A (spec)', learner='spec', rep=[2, 3])
        import pandas as pd
        out = summarize_frame(pd.concat([old, new]), truth=.3)
        self.assertEqual(len(out), 1)
        self.assertEqual(int(out['n_reps'].iloc[0]), 4)

    def frame(self, **extra):
        import pandas as pd
        return pd.DataFrame(dict({'scenario': 'I', 'spec': 'correct', 'label': 'IPW-A',
                                  'rep': [0, 1], 'n': 2500, 'estimate': [.2, .4], 'error': ''}, **extra))

    def test_duplicates_and_mixed_n_are_refused(self):
        from summarize import summarize_frame
        for bad in ({'rep': [0, 0]}, {'n': [500, 2500]}):
            with self.assertRaises(ValueError):
                summarize_frame(self.frame(**bad), truth=.3)

    def test_nonfinite_estimates_count_as_failures(self):
        from summarize import summarize_frame
        row = summarize_frame(self.frame(estimate=[.3, np.inf]), truth=.3).iloc[0]
        self.assertEqual((row['n_reps'], row['n_errors']), (1, 1))
        self.assertAlmostEqual(row['bias_x100'], 0)

    def test_bootstrap_failures_are_reported(self):
        from summarize import summarize_frame, to_markdown
        s = summarize_frame(self.frame(boot_ok=[2, 2], boot_failed=[8, 8]), truth=.3)
        self.assertEqual((s.iloc[0]['boot_fail_pct'], s.iloc[0]['n_boot_ci']), (80, 0))
        self.assertIn('80.0', to_markdown(s, 't'))


class MITests(unittest.TestCase):
    def test_continuous_missing_variable_is_refused(self):
        from methods import MethodNotAvailable
        d = SCENARIOS['D1-I'](np.random.default_rng(1), 500)
        with self.assertRaises(MethodNotAvailable):
            run_method('MI', d, {}, 1, np.random.default_rng(0))


class CompareTests(unittest.TestCase):
    def test_unmatched_and_duplicate_datasets(self):
        import pandas as pd
        sys.path.insert(0, str(HERE / 'compare_to_original'))
        import compare
        r = pd.DataFrame([dict(scenario='I', method='TMLE', spec=s, rep=k, estimate=.3)
                          for s in compare.SPECS for k in (1, 2)])
        p = r.drop(columns='method').assign(error='')
        tm = compare.match(r, p[p['rep'] == 1])
        self.assertEqual((tm['_merge'] == 'left_only').sum(), 3)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            r.to_csv(tmp / 'r.csv', index=False)
            p[p['rep'] == 1].to_csv(tmp / 'p.csv', index=False)
            compare.main(tmp / 'r.csv', tmp / 'p.csv', tmp / 'o.md')
            self.assertIn('| I | correct | 2 | ok | missing |', (tmp / 'o.md').read_text())
        with self.assertRaises(pd.errors.MergeError):
            compare.match(r, pd.concat([p, p]))


if __name__ == '__main__':
    unittest.main()
