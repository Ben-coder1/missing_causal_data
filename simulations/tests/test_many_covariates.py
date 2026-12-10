"""Checks for the ten-covariate scenarios (dgp/many_covariates.py).
Run from simulations/:  python3 -m unittest tests.test_many_covariates -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from config import STUDIES  # noqa: E402
from dgp import SCENARIOS  # noqa: E402
from dgp.many_covariates import MANY_COVARIATE_SCENARIOS, SHAPES, TAILS, covariate_linear_predictor  # noqa: E402
from methods import METHODS  # noqa: E402
from nuisance.working_models import choose_models  # noqa: E402


class ManyCovariateTests(unittest.TestCase):
    def test_registered_with_ten_covariates(self):
        self.assertEqual(set(MANY_COVARIATE_SCENARIOS),
                         {f'{p}-{s}' for p in ('K10', 'K10t') for s in SHAPES}
                         - {'K10t-smooth', 'K10t-riskscore'})
        for name, scenario in MANY_COVARIATE_SCENARIOS.items():
            self.assertIs(SCENARIOS[name], scenario)
            self.assertEqual(len(scenario.confounder_names), 10)
        self.assertEqual(STUDIES['many_covariates']['scenarios'],
                         ['K10-linear', 'K10-additive', 'K10-interactions'])
        self.assertEqual(STUDIES['many_covariates_t5']['scenarios'],
                         ['K10t-linear', 'K10t-additive', 'K10t-interactions'])
        self.assertEqual(STUDIES['many_covariates_large_n']['sizes'], [5000, 10000])
        self.assertEqual(STUDIES['many_covariates']['sizes'], [100])
        self.assertEqual(STUDIES['many_covariates_t5']['sizes'], [100, 500])

    def test_t5_covariates_keep_the_variance_with_heavier_tails(self):
        from scipy.stats import kurtosis
        normal = MANY_COVARIATE_SCENARIOS['K10-linear'].draw(np.random.default_rng(4), 200_000)
        heavy = MANY_COVARIATE_SCENARIOS['K10t-linear'].draw(np.random.default_rng(4), 200_000)
        self.assertEqual(TAILS, ('normal', 't5'))
        for name in ('L_M1', 'L_M5'):
            self.assertAlmostEqual(heavy[name].std(), normal[name].std(), delta=.02)
            self.assertGreater(kurtosis(heavy[name]), kurtosis(normal[name]) + 1)

    def test_about_30_percent_of_exposure_missing(self):
        for name, scenario in MANY_COVARIATE_SCENARIOS.items():
            with self.subTest(scenario=name):
                self.assertAlmostEqual(scenario.diagnostics(n=200_000, seed=1)['missing_A'], .30,
                                       delta=.01)

    def test_shapes_differ_only_where_stated(self):
        rng = np.random.default_rng(0)
        covariates = {name: rng.normal(size=1000) for name in ('L_M1', 'L_M2', 'L_M3', 'L_M4',
                                                               'L_M5')}
        covariates.update({name: rng.integers(0, 2, 1000) for name in ('L_O', 'L_M6', 'L_M7',
                                                                       'L_M8', 'L_M9')})
        lin, inter = covariate_linear_predictor(covariates,
                                                'linear'), covariate_linear_predictor(covariates,
                                                                                      'interactions')
        products = (
            0.6 * covariates['L_M1'] * covariates['L_M2']
            - 0.8 * covariates['L_M3'] * covariates['L_M6']
            + 0.8 * covariates['L_O'] * covariates['L_M7']
            - 0.5 * covariates['L_M4'] * covariates['L_M5']
            + 0.6 * covariates['L_M1'] * covariates['L_M4'] * covariates['L_M8']
            - 0.3
        )
        np.testing.assert_allclose(inter - lin, products)

    def test_true_outcome_spec_recovers_the_outcome(self):
        for name, scenario in MANY_COVARIATE_SCENARIOS.items():
            with self.subTest(scenario=name):
                data = scenario(np.random.default_rng(2), 300_000)
                models = choose_models('true_outcome', data.meta)
                ok = data.exposure_observed & data.each_confounder_observed.all(axis=1)
                X = np.column_stack((np.ones(ok.sum()), data.exposure[ok],
                                     data.observed_confounders[ok], data.missing_confounders[ok]))
                fit = models['outcome'].fit(X, data.outcome[ok])
                truth = scenario.outcome.prob(_view(data.full, ok, scenario.outcome.uses))
                error = np.abs(fit.predict(X) - truth)
                self.assertLess(error.mean(), .005)
                self.assertLess(np.quantile(error, .999), .02)

    def test_every_learner_runs_at_n_100(self):
        for name in ('K10-interactions', 'K10t-interactions', 'K10-smooth', 'K10-riskscore'):
            self._every_learner_runs(MANY_COVARIATE_SCENARIOS[name])

    def _every_learner_runs(self, scenario):
        data = scenario(np.random.default_rng(3), 100)
        for learner in STUDIES['many_covariates']['learners']:
            for method in ('TMLE', 'CVTMLE'):
                with self.subTest(learner=learner, method=method):
                    models = choose_models('main_effects', data.meta, learner=learner, method=method)
                    out = METHODS[method](data, models, rng=np.random.default_rng(0))
                    self.assertTrue(np.isfinite(out['estimate']) and np.isfinite(out['if_se']))

    def test_large_n_study_learners_run(self):
        data = MANY_COVARIATE_SCENARIOS['K10-smooth'](np.random.default_rng(5), 1000)
        for learner in STUDIES['many_covariates_large_n']['learners']:
            with self.subTest(learner=learner if isinstance(learner, str) else learner[0]):
                models = choose_models('main_effects', data.meta, learner=learner, method='CVTMLE')
                out = METHODS['CVTMLE'](data, models, rng=np.random.default_rng(0))
                self.assertTrue(np.isfinite(out['estimate']) and np.isfinite(out['if_se']))


def _view(full, keep, uses):
    from dgp.builder import _View
    data = {name: np.asarray(full[name])[keep] for name in uses}
    return _View(data, uses, 'outcome', int(keep.sum()))


if __name__ == '__main__':
    unittest.main()
