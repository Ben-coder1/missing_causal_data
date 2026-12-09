"""Checks for the D1-D4 families and stress dials (dgp/families.py).
Run from simulations/:  python3 -m unittest tests.test_families -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from dgp import PAPER_SCENARIOS, SCENARIOS  # noqa: E402
from dgp.families import (FAMILIES, FAMILY_SCENARIOS, MISSING_SHARES,  # noqa: E402
                          POSITIVITY_GAMMAS, STRUCTURES, make_family)

N = 200_000


class FamilyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.diag = {name: sc.diagnostics(n=N, seed=3) for name, sc in FAMILY_SCENARIOS.items()}

    def test_all_families_and_dials_registered(self):
        expected = {f'{f}-{s}' for f in FAMILIES for s in STRUCTURES}
        expected |= {f'D2-I-pos{g}' for g in POSITIVITY_GAMMAS[1:]}
        expected |= {'D2-I-miss15', 'D2-I-miss50'}
        expected |= {f'{c}-{s}-{m}' for c, m in (('D1', 'nlmiss'), ('D2', 'linmiss')) for s in ('IA', 'IB')}
        self.assertEqual(set(FAMILY_SCENARIOS), expected)
        for name in expected:
            self.assertIn(name, SCENARIOS)
        self.assertEqual(list(PAPER_SCENARIOS), ['I', 'II', 'III'])

    def test_calibrated_missing_shares(self):
        for name, d in self.diag.items():
            sc = FAMILY_SCENARIOS[name]
            target = sc.meta['missing_share']
            with self.subTest(scenario=name):
                self.assertAlmostEqual(d['missing_A'], target, delta=.01)
                lm_target = target if sc.structure == 'joint' else .20
                for lm in ('L_M1', 'L_M2'):
                    self.assertAlmostEqual(d[f'missing_{lm}'], lm_target, delta=.01)

    def test_shapes_and_order(self):
        sc = SCENARIOS['D4-IB']
        d = sc(np.random.default_rng(0), 300)
        self.assertEqual(d.L_O.shape, (300, 1))
        self.assertEqual(d.L_M.shape, (300, 2))
        self.assertEqual(sc.L_M_names, ['L_M2', 'L_M1'])     # binary first
        self.assertEqual((d.meta['lm1_col'], d.meta['lm2_col']), (1, 0))
        observed = d.L_M[~np.isnan(d.L_M[:, 0]), 0]
        self.assertTrue(set(np.unique(observed)) <= {0., 1.})

    def test_truth_shared_within_outcome_model(self):
        # Truth depends only on covariates and outcome: D1 = D2, D3 = D4,
        # the same across structures and dials.
        t = {name: sc.truth(1) for name, sc in FAMILY_SCENARIOS.items()}
        linear = {v for k, v in t.items() if k.startswith(('D1', 'D2'))}
        nonlinear = {v for k, v in t.items() if k.startswith(('D3', 'D4'))}
        self.assertEqual(len(linear), 1)
        self.assertEqual(len(nonlinear), 1)
        self.assertNotAlmostEqual(linear.pop(), nonlinear.pop(), places=3)
        details = FAMILY_SCENARIOS['D1-I'].truth_details(1)
        self.assertEqual(details['method'], 'monte_carlo')
        self.assertLess(details['mc_se'], 2e-4)

    def test_truth_matches_direct_simulation_of_Y1(self):
        sc = FAMILY_SCENARIOS['D4-I']
        rng = np.random.default_rng(9)
        draws = sc.draw(rng, 1_000_000)
        draws['A'] = np.ones_like(draws['A'])
        from dgp.builder import _View
        p = sc.outcome.mean(_View(draws, sc.outcome.uses, 'outcome', len(draws['A'])))
        y1 = rng.random(p.shape) < p
        self.assertAlmostEqual(y1.mean(), sc.truth(1), delta=.002)

    def test_positivity_dial_pushes_pi_A_to_the_edges(self):
        extreme = []
        for gamma in POSITIVITY_GAMMAS:
            name = 'D2-I' if gamma == 1 else f'D2-I-pos{gamma}'
            pi = self.diag[name]['pi_A']
            extreme.append(min(pi['q01'], 1 - pi['q99']))
        self.assertGreater(extreme[0], .025)          # gamma = 1 is well inside
        self.assertTrue(extreme[0] > extreme[1] > extreme[2])

    def test_missing_dial(self):
        for share in MISSING_SHARES:
            name = 'D2-I' if share == .30 else f'D2-I-miss{round(100 * share)}'
            self.assertAlmostEqual(self.diag[name]['missing_A'], share, delta=.01)

    def test_identification_checks_pass(self):
        for sc in FAMILY_SCENARIOS.values():
            sc.check_identification()

    def test_make_family_rejects_bad_dials(self):
        with self.assertRaises(ValueError):
            make_family('D2', 'IA', missing_share=.5)
        with self.assertRaises(ValueError):
            make_family('D5', 'I')
        for shape in ('linear', 'nonlinear'):                  # R depends on L_O only
            with self.assertRaises(ValueError):
                make_family('D2', 'I', missingness=shape)
        self.assertFalse(SCENARIOS['D2-I'].meta['nonlinear_missingness'])
        with self.assertRaises(ValueError):
            make_family('D1', 'IA', missingness='curved')

    def test_missingness_shape_is_set_apart_from_the_exposure(self):
        draws = {name: SCENARIOS[name].draw(np.random.default_rng(0), 50_000)
                 for name in ('D1-IB', 'D1-IB-nlmiss', 'D2-IB-linmiss', 'D2-IB')}
        same = lambda a, b, key: np.array_equal(draws[a][key], draws[b][key])
        self.assertTrue(same('D1-IB', 'D1-IB-nlmiss', 'A'))      # exposure follows the family
        self.assertTrue(same('D2-IB', 'D2-IB-linmiss', 'A'))
        self.assertFalse(same('D1-IB', 'D1-IB-nlmiss', 'R_A'))   # missingness does not
        self.assertEqual(SCENARIOS['D1-IB-nlmiss'].meta['nonlinear_missingness'], True)
        self.assertEqual(SCENARIOS['D2-IB-linmiss'].meta['nonlinear_missingness'], False)
        self.assertEqual(make_family('D2', 'IB', missingness='nonlinear').name, 'D2-IB')




class FamilySpecTests(unittest.TestCase):
    def test_saturated_refuses_continuous_columns(self):
        from nuisance.working_models import Saturated
        with self.assertRaises(ValueError):
            Saturated()(np.column_stack((np.ones(4), [.1, .5, 2., 3.])))

    def test_specs_fit_and_true_outcome_uses_generating_terms(self):
        from nuisance import choose_models
        from nuisance.working_models import true_outcome_terms
        d = SCENARIOS['D3-IB'](np.random.default_rng(1), 400)
        for specs_name in ('main_effects', 'true_outcome'):
            models = choose_models(specs_name, d.meta)
            self.assertEqual(set(models), {'outcome', 'backward', 'pi_A', 'pi_RA', 'pi_RL'})
        design = choose_models('true_outcome', d.meta)['outcome'].design
        X = np.column_stack((np.ones(3), [1, 0, 1], [0, 1, 1], [1, 1, 0], [-1., .5, 2.]))
        Z = design(X)          # columns: 1, A, L_O, L_M2, L_M1
        expected = true_outcome_terms(True)({'A': X[:, 1], 'L_O': X[:, 2],
                                             'L_M2': X[:, 3], 'L_M1': X[:, 4]})
        np.testing.assert_array_equal(Z[:, 0], 1)
        np.testing.assert_allclose(Z[:, 1:], np.column_stack(expected))
        with self.assertRaises(ValueError):
            choose_models('correct', d.meta)

    def test_spline_splines_only_continuous_columns(self):
        from nuisance.learners import make_learner
        rng = np.random.default_rng(0)
        X = np.column_stack((rng.integers(0, 2, 500), rng.normal(size=500)))
        y = rng.random(500) < 1 / (1 + np.exp(-(X[:, 0] + X[:, 1] ** 2 - 1)))
        model = make_learner('spline').fit(X, y)
        self.assertEqual(list(model.splines_), [1])             # only the continuous column
        self.assertEqual(model._design(X).shape[1], 1 + 7)

    def test_spline_interactions(self):
        from nuisance.learners import make_learner
        rng = np.random.default_rng(1)
        X = np.column_stack((rng.integers(0, 2, 800), rng.integers(0, 2, 800), rng.normal(size=800)))
        y = rng.random(800) < 1 / (1 + np.exp(-(2 * X[:, 0] * X[:, 1] * (X[:, 2] > 0) - .5)))
        widths = {}
        for name in ('spline', 'spline_int2', 'spline_int3'):
            model = make_learner(name).fit(X, y)
            widths[name] = model._design(X).shape[1]
        # main: 1 + 1 + 7; pairs: 1 + 7 + 7; triple: 7
        self.assertEqual(widths, {'spline': 9, 'spline_int2': 24, 'spline_int3': 31})
        loss = {name: -np.mean(np.log(np.where(y, *make_learner(name).fit(X, y).predict_proba(X)[:, ::-1].T)))
                for name in ('spline', 'spline_int3')}
        self.assertLess(loss['spline_int3'], loss['spline'])           # the three-way signal is picked up

    def test_spline_is_configurable(self):
        from nuisance.learners import DEFAULT_PARAMS, make_learner
        default = make_learner('spline')
        self.assertEqual((default.n_knots, default.C), (DEFAULT_PARAMS['spline']['n_knots'], 1.0))
        custom = make_learner('spline', params={'n_knots': 8, 'C': .5})
        self.assertEqual((custom.n_knots, custom.degree, custom.C), (8, 3, .5))

    def test_learner_settings_and_old_names(self):
        from nuisance import choose_models
        from nuisance.learners import make_learner
        d = SCENARIOS['I'](np.random.default_rng(0), 300)
        spline = make_learner('spline', params={'n_knots': 7})
        self.assertEqual((spline.n_knots, spline.degree), (7, 3))
        with self.assertRaises(ValueError):
            make_learner('logistic_main', params={'C': 1})
        spec_models = choose_models('correct', d.meta)
        for old in ('parametric', 'spec'):
            same = choose_models('correct', d.meta, old, 'TMLE')
            self.assertEqual({k: type(v) for k, v in same.items()}, {k: type(v) for k, v in spec_models.items()})
        spline = choose_models('correct', d.meta, 'spline', 'TMLE', {'spline': {'n_knots': 6}})
        self.assertEqual(spline['pi_A'].n_knots, 6)
        self.assertEqual(spline['probability_bound'], 1e-3)          # ML learners are bounded
        self.assertNotIn('probability_bound', choose_models('correct', d.meta, 'logistic_main', 'TMLE'))
        self.assertNotIn('probability_bound', spec_models)
        for key in ('outcome', 'backward'):          # only the pi models change
            self.assertEqual(type(spline[key].design), type(spec_models[key].design))
            self.assertEqual(vars(spline[key].design), vars(spec_models[key].design))
        for method in ('IPW', None):
            with self.assertRaises(ValueError):
                choose_models('correct', d.meta, 'spline', method)

    def test_any_model_object_is_a_learner(self):
        import run_study
        from sklearn.linear_model import LogisticRegression
        from nuisance import choose_models
        from nuisance.learners import learner_name
        d = SCENARIOS['I'](np.random.default_rng(0), 300)
        model = LogisticRegression(C=.5)
        for learner, name in ((model, 'LogisticRegression'), (('lr_half', model), 'lr_half')):
            self.assertEqual(learner_name(learner), name)
            models = choose_models('correct', d.meta, learner, 'TMLE')
            self.assertIsNot(models['pi_A'], model)            # a copy for each fit
            self.assertEqual(models['pi_A'].C, .5)
        seeded = choose_models('correct', d.meta, LogisticRegression(), 'TMLE')['pi_A']
        self.assertEqual(seeded.random_state, 0)                    # seeded when left unset
        with self.assertRaises(TypeError):
            choose_models('correct', d.meta, object(), 'TMLE')
        with self.assertRaises(ValueError):
            choose_models('correct', d.meta, ('lr', model), 'TMLE', {'lr': {'C': 1}})
        rows = run_study.run_task(('D2-IB', 0, 400, 0, ['main_effects'], ['TMLE'],
                                   ['spline', ('lr_half', model)], 'test', {}))
        self.assertEqual([r['learner'] for r in rows], ['spline', 'lr_half'])
        self.assertFalse([r['error'] for r in rows if r['error']])

    def test_model_object_edge_cases(self):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from nuisance.learners import learner_name, make_learner

        class Plain:                       # fit/predict_proba but no get_params
            def fit(self, X, y):
                self.classes_ = np.unique(y)
                self.p = y.mean()
                return self

            def predict_proba(self, X):
                return np.column_stack((np.full(len(X), 1 - self.p), np.full(len(X), self.p)))

        X, y = np.random.default_rng(0).normal(size=(50, 2)), np.r_[np.zeros(25), np.ones(25)]
        self.assertTrue(np.allclose(make_learner(Plain()).fit(X, y).predict_proba(X)[:, 1], .5))
        pipe = make_learner(make_pipeline(StandardScaler(), LogisticRegression()), seed=7)
        self.assertEqual(pipe.get_params()['logisticregression__random_state'], 7)
        for reserved in ('spec', 'parametric', 'spline'):
            with self.assertRaises(ValueError):
                learner_name((reserved, Plain()))

    def test_old_settings_and_rows_still_resume(self):
        import csv
        import json
        import tempfile
        import run_study
        MLP_PARAMS = {'hidden_layer_sizes': [32, 16], 'alpha': 1e-3}     # as in earlier results
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            old = {'learners': ['parametric', 'mlp'], 'mlp_params': dict(MLP_PARAMS, hidden_layer_sizes=[8])}
            (out / 'settings.json').write_text(json.dumps(old))
            (out / 'raw.csv').write_text('x\n')
            run_study.check_settings(out, {'learners': ['spec', 'mlp'], 'learner_settings': {
                'spec': None, 'mlp': dict(MLP_PARAMS, hidden_layer_sizes=[8])}})
            with self.assertRaises(SystemExit):
                run_study.check_settings(out, {'learners': ['spec', 'mlp'], 'learner_settings': {
                    'spec': None, 'mlp': MLP_PARAMS}})
            row = dict.fromkeys(run_study.FIELDS, '')
            row.update(scenario='I', rep=0, spec='correct', method='IPW', learner='parametric')
            with open(out / 'raw.csv', 'w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=run_study.FIELDS)
                writer.writeheader()
                writer.writerow(row)
            self.assertEqual(run_study.completed_datasets(out / 'raw.csv', [('correct', 'IPW', 'spec')]),
                             {('I', 0)})

    def test_row_cut_inside_the_error_field_is_rerun(self):
        import csv
        import tempfile
        import run_study
        row = dict.fromkeys(run_study.FIELDS, '')
        row.update(scenario='I', spec='correct', method='MI', learner='spec',
                   error='not available: a, "quoted"\nreason')
        expected = [('correct', 'MI', 'spec')]
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / 'raw.csv'
            with open(raw, 'w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=run_study.FIELDS)
                writer.writeheader()
                writer.writerows([dict(row, rep=0), dict(row, rep=1)])
            whole = raw.read_bytes()
            self.assertEqual(run_study.completed_datasets(raw, expected), {('I', 0), ('I', 1)})
            # Cut off the end, the quote, inside the second line, and at the line break.
            for cut in (2, 3, 6, len(b'reason"\r\n')):
                raw.write_bytes(whole[:-cut])
                with self.subTest(cut=cut):
                    self.assertEqual(run_study.completed_datasets(raw, expected), {('I', 0)})
                    with open(raw, newline='') as handle:
                        kept = list(csv.DictReader(handle))
                    self.assertEqual([r['rep'] for r in kept], ['0'])
                    self.assertEqual(kept[0]['error'], row['error'])
            raw.write_bytes(whole[:-3] + 'é'.encode()[:1])
            self.assertEqual(run_study.completed_datasets(raw, expected), {('I', 0)})

    def test_family_task_runs_both_learners(self):
        import run_study
        rows = run_study.run_task(('D2-IB', 0, 600, 0, ['main_effects'], ['TMLE'],
                                   ['logistic_main', 'spline'], 'test', None))
        self.assertEqual([r['label'] for r in rows], ['TMLE-B (logistic_main)', 'TMLE-B (spline)'])
        for r in rows:
            self.assertEqual(r['error'], '')
            self.assertTrue(np.isfinite(r['estimate']))


if __name__ == '__main__':
    unittest.main()
