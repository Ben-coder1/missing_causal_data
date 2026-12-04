"""Checks for the scenario builder (dgp/builder.py). Run from simulations/:
    python3 -m unittest tests.test_builder -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'tests'))

from dgp import PAPER_SCENARIOS, SCENARIOS, TRUTH  # noqa: E402
from dgp.builder import (Bernoulli, Custom, IdentificationError, Normal,  # noqa: E402
                         Scenario, ScenarioError, UndeclaredDependency, Var)
from legacy_scenarios import LEGACY  # noqa: E402


def small_scenario(structure='joint', missingness=None, outcome=None, check=True):
    """Continuous L_M1, binary L_O and L_M2, with an exogenous U5."""
    covariates = [
        Var('U1', 'U', Normal()),
        Var('U5', 'U', Normal()),
        Var('L_O', 'L_O', Bernoulli(lambda c: expit(c.U1), uses='U1')),
        Var('L_M1', 'L_M', Normal(lambda c: .7 * c.U1, .5, uses='U1')),
        Var('L_M2', 'L_M', Bernoulli(lambda c: expit(1 - c.U1), uses='U1')),
    ]
    L = ('L_O', 'L_M1', 'L_M2')
    if missingness is None:
        missingness = {'R': Bernoulli(lambda c: expit(1 - c.L_O), uses='L_O')}
    if outcome is None:
        outcome = Bernoulli(lambda c: expit(-1 + c.A - .8 * c.L_M1 + c.L_O * c.L_M2),
                            uses=('A',) + L)
    return Scenario('small', covariates,
                    exposure=Bernoulli(lambda c: expit(c.L_M1 - c.L_M2 + c.L_O), uses=L),
                    outcome=outcome, structure=structure, missingness=missingness,
                    check=check)


class PaperScenarioTests(unittest.TestCase):
    def test_builder_reproduces_the_hand_written_scenarios(self):
        for name, legacy in LEGACY.items():
            for seed in (0, 1, 2):
                new = SCENARIOS[name](np.random.default_rng(seed), 3000)
                old = legacy(np.random.default_rng(seed), 3000)
                with self.subTest(scenario=name, seed=seed):
                    for field in ('Y', 'A', 'L_O', 'L_M'):
                        np.testing.assert_array_equal(getattr(new, field), getattr(old, field))
                    for key in ('identification', 'lm1_col', 'lm2_col'):
                        self.assertEqual(new.meta[key], old.meta[key])

    def test_exact_truth_matches_hand_computed_truth(self):
        for name, scenario in PAPER_SCENARIOS.items():
            for a in (0, 1):
                details = scenario.truth_details(a)
                self.assertEqual(details['method'], 'exact')
                self.assertAlmostEqual(details['value'], TRUTH[a], places=12)

    def test_monte_carlo_truth_agrees_with_exact(self):
        scenario = SCENARIOS['I']
        variables = scenario._truth_variables()
        mc = scenario._monte_carlo_truth(1, variables, 2_000_000, 0, 500_000)
        self.assertLess(abs(mc['value'] - TRUTH[1]), 4 * mc['mc_se'])
        self.assertLess(mc['mc_se'], 5e-4)

    def test_truth_ignores_unmeasured_variables_outside_the_outcome(self):
        names = {v.name for v in SCENARIOS['II']._truth_variables()}
        self.assertEqual(names, {'U1', 'U2', 'U3', 'L_M1', 'L_M2', 'L_O'})

    def test_diagnostics_missing_shares(self):
        # README: I about 31%; II A 21%, L_M 18%; III A 28%, L_M1 18%, L_M2 20%.
        expected = {'I': (.31, .31), 'II': (.21, .18), 'III': (.28, .18)}
        for name, (a, lm1) in expected.items():
            d = SCENARIOS[name].diagnostics(n=200_000)
            self.assertAlmostEqual(d['missing_A'], a, delta=.015)
            self.assertAlmostEqual(d['missing_L_M1'], lm1, delta=.015)
            self.assertLess(d['pi_A']['min'], d['pi_A']['max'])


class BuilderTests(unittest.TestCase):
    def test_shapes_and_roles(self):
        sc = small_scenario()
        d = sc.simulate(np.random.default_rng(0), 500)
        self.assertEqual(d.L_O.shape, (500, 1))
        self.assertEqual(d.L_M.shape, (500, 2))
        self.assertNotIn('U1', d.meta['L_M_names'] + d.meta['L_O_names'])
        self.assertEqual(sc.L_M_names, ['L_M1', 'L_M2'])
        np.testing.assert_array_equal(d.R_A, d.R_L[:, 0])

    def test_continuous_covariate_gives_monte_carlo_truth(self):
        details = small_scenario().truth_details(1, n_mc=400_000)
        self.assertEqual(details['method'], 'monte_carlo')
        self.assertGreater(details['mc_se'], 0)
        # A large simulated sample with Y^1 drawn directly agrees.
        sc = small_scenario()
        rng = np.random.default_rng(5)
        data = sc.simulate(rng, 400_000).full
        c = dict(data, A=np.ones_like(data['A']))
        p = expit(-1 + 1 - .8 * c['L_M1'] + c['L_O'] * c['L_M2'])
        self.assertAlmostEqual(p.mean(), details['value'], delta=.003)

    def test_scenarios_are_callables(self):
        sc = small_scenario()
        a = sc(np.random.default_rng(3), 50)
        b = sc.simulate(np.random.default_rng(3), 50)
        np.testing.assert_array_equal(a.Y, b.Y)

    def test_undeclared_dependency_is_caught_when_drawing(self):
        outcome = Bernoulli(lambda c: expit(c.A + c.L_M1), uses=('A',))
        sc = small_scenario(outcome=outcome)
        with self.assertRaises(UndeclaredDependency):
            sc.simulate(np.random.default_rng(0), 10)

    def test_covariate_cannot_use_a_later_variable(self):
        with self.assertRaises(ScenarioError):
            Scenario('bad', [Var('L_O', 'L_O', Bernoulli(.5, uses='L_M1')),
                             Var('L_M1', 'L_M', Bernoulli(.5))],
                     exposure=Bernoulli(.5), outcome=Bernoulli(.5),
                     structure='joint', missingness={'R': Bernoulli(.8)})

    def test_wrong_indicator_names_are_refused(self):
        with self.assertRaises(ScenarioError):
            small_scenario('B', missingness={'R_L': Bernoulli(.8), 'R_A': Bernoulli(.8)})

    def test_outcome_dependent_missingness_draws_Y_first(self):
        sc = small_scenario(missingness={'R': Bernoulli(lambda c: expit(1 - c.Y), uses='Y')},
                            check=False)
        self.assertTrue(sc.y_first)
        d = sc.simulate(np.random.default_rng(0), 50_000)
        # Y = 1 rows are observed less often.
        self.assertLess(d.R_A[d.Y == 1].mean(), d.R_A[d.Y == 0].mean())

    def test_custom_dist(self):
        covariates = [Var('L_O', 'L_O', Bernoulli(.5)),
                      Var('L_M1', 'L_M', Custom(lambda rng, c: rng.exponential(size=c.n)))]
        sc = Scenario('custom', covariates, exposure=Bernoulli(.5),
                      outcome=Bernoulli(lambda c: expit(c.A - c.L_M1), uses=('A', 'L_M1')),
                      structure='joint', missingness={'R': Bernoulli(.7)})
        self.assertEqual(sc.truth_details(1, n_mc=10_000)['method'], 'monte_carlo')


class IdentificationTests(unittest.TestCase):
    def test_paper_scenarios_pass(self):
        for scenario in SCENARIOS.values():
            scenario.check_identification()

    def test_outcome_may_not_use_U(self):
        outcome = Bernoulli(lambda c: expit(c.A + c.U1), uses=('A', 'U1'))
        with self.assertRaises(IdentificationError):
            small_scenario(outcome=outcome)

    def test_joint_R_may_not_use_missing_variables(self):
        for uses in ('L_M1', 'A', 'U1'):
            with self.subTest(uses=uses), self.assertRaises(IdentificationError):
                small_scenario(missingness={'R': Bernoulli(.8, uses=uses)})
        small_scenario(missingness={'R': Bernoulli(.8, uses=('L_O', 'U5'))})

    def test_joint_R_may_not_use_Y(self):
        with self.assertRaises(IdentificationError):
            small_scenario(missingness={'R': Bernoulli(.8, uses=('L_O', 'Y'))})

    def test_shared_unmeasured_cause_is_caught(self):
        # U0 -> U1 -> R and U0 -> L_M1: U1 is not an ancestor of L_M1.
        covariates = [Var('U0', 'U', Bernoulli(.5)),
                      Var('U1', 'U', Bernoulli(lambda c: .1 + .8 * c.U0, uses='U0')),
                      Var('L_O', 'L_O', Bernoulli(.5)),
                      Var('L_M1', 'L_M', Bernoulli(lambda c: .1 + .8 * c.U0, uses='U0'))]
        bad = Bernoulli(lambda c: .1 + .8 * c.U1, uses='U1')
        for structure, missingness in (('joint', {'R': bad}), ('A', {'R_L': bad, 'R_A': Bernoulli(.9)}),
                                       ('B', {'R_L1': bad, 'R_A': Bernoulli(.9)})):
            with self.subTest(structure=structure), self.assertRaises(IdentificationError):
                Scenario('bad', covariates, Bernoulli(.5), Bernoulli(.5, uses='L_M1'),
                         structure, missingness)

    def test_positivity_is_checked(self):
        sc = small_scenario(missingness={'R': Bernoulli(lambda c: c.L_O, uses='L_O')})
        with self.assertRaises(IdentificationError):
            sc.simulate(np.random.default_rng(0), 10)

    def test_truth_without_outcome_covariates(self):
        sc = small_scenario(outcome=Bernoulli(lambda c: .2 + .4 * c.A, uses='A'))
        self.assertAlmostEqual(sc.truth(1), .6)
        self.assertEqual(sc.truth_details(1)['method'], 'exact')

    def test_I_A_R_L_must_be_MAR_given_L_O(self):
        ok = {'R_L': Bernoulli(.8, uses=('L_O', 'U5')),
              'R_A': Bernoulli(.8, uses=('A', 'L_M1', 'R_L', 'U1'))}
        small_scenario('A', missingness=ok)
        for uses in ('L_M1', 'A', 'U1'):
            bad = dict(ok, R_L=Bernoulli(.8, uses=uses))
            with self.subTest(uses=uses), self.assertRaises(IdentificationError):
                small_scenario('A', missingness=bad)
        with self.assertRaises(IdentificationError):
            small_scenario('A', missingness=dict(ok, R_A=Bernoulli(.8, uses='Y')))

    def test_I_B_R_Lk_may_use_earlier_L_M_only(self):
        ok = {'R_L1': Bernoulli(.8, uses='L_O'),
              'R_L2': Bernoulli(.8, uses=('L_O', 'L_M1', 'R_L1')),
              'R_A': Bernoulli(.8, uses=('A', 'L_M2'))}
        small_scenario('B', missingness=ok)
        for name, uses in (('R_L1', 'L_M1'), ('R_L2', 'L_M2'), ('R_L1', 'R_L2')):
            bad = dict(ok, **{name: Bernoulli(.8, uses=uses)})
            with self.subTest(name=name, uses=uses), self.assertRaises((IdentificationError, ScenarioError)):
                small_scenario('B', missingness=bad)

    def test_probabilities_outside_0_1_raise(self):
        for p in (1.25, -.1, np.nan):
            for check in (True, False):
                sc = small_scenario(outcome=Bernoulli(p), check=check)
                with self.subTest(p=p, check=check), self.assertRaises(ScenarioError):
                    sc.truth(1)
                with self.subTest(p=p, check=check), self.assertRaises(ScenarioError):
                    sc.simulate(np.random.default_rng(0), 10)

    def test_check_can_be_turned_off(self):
        sc = small_scenario(missingness={'R': Bernoulli(.8, uses='L_M1')}, check=False)
        sc.simulate(np.random.default_rng(0), 10)


if __name__ == '__main__':
    unittest.main()
