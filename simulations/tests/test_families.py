"""Checks for the step 4 families and stress dials (dgp/families.py).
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




class FamilySpecTests(unittest.TestCase):
    def test_saturated_refuses_continuous_columns(self):
        from nuisance.specs import Saturated
        with self.assertRaises(ValueError):
            Saturated()(np.column_stack((np.ones(4), [.1, .5, 2., 3.])))

    def test_specs_fit_and_true_outcome_uses_generating_terms(self):
        from nuisance import choose_models
        from nuisance.specs import true_outcome_terms
        d = SCENARIOS['D3-IB'](np.random.default_rng(1), 400)
        for spec in ('main_effects', 'true_outcome'):
            models = choose_models(spec, d.meta)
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

    def test_mlp_is_configurable(self):
        from nuisance.learners import MLP_PARAMS, make_learner
        default = make_learner('mlp').base.steps[-1][1]
        self.assertEqual(default.hidden_layer_sizes, MLP_PARAMS['hidden_layer_sizes'])
        custom = make_learner('mlp', mlp_params={'hidden_layer_sizes': [8], 'alpha': .5})
        self.assertEqual(custom.base.steps[-1][1].hidden_layer_sizes, (8,))
        self.assertEqual(custom.base.steps[-1][1].alpha, .5)
        scalar = make_learner('mlp', mlp_params={'hidden_layer_sizes': 64, 'random_state': 3})
        self.assertEqual(scalar.base.steps[-1][1].hidden_layer_sizes, (64,))
        self.assertEqual(scalar.base.steps[-1][1].random_state, 3)

    def test_row_cut_inside_the_error_field_is_rerun(self):
        import csv
        import tempfile
        import run_study
        row = dict.fromkeys(run_study.FIELDS, '')
        row.update(scenario='I', spec='correct', method='MI', learner='parametric',
                   error='not available: a, "quoted"\nreason')
        expected = [('correct', 'MI', 'parametric')]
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

    def test_step4_task_runs_both_learners(self):
        import run_study
        rows = run_study.run_task(('D2-IB', 0, 600, 0, ['main_effects'], ['TMLE'],
                                   ['logistic_main', 'mlp'], 'test', None))
        self.assertEqual([r['label'] for r in rows], ['TMLE-B (logistic_main)', 'TMLE-B (mlp)'])
        for r in rows:
            self.assertEqual(r['error'], '')
            self.assertTrue(np.isfinite(r['estimate']))


if __name__ == '__main__':
    unittest.main()
