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

from dgp import PAPER_SCENARIOS, SCENARIOS  # noqa: E402
from dgp.builder import (Bernoulli, Custom, IdentificationError, Normal,  # noqa: E402
                         Scenario, ScenarioError, UndeclaredDependency, Var)


def small_scenario(structure='joint', missingness=None, outcome=None, check=True):
    """Continuous L_M1, binary L_O and L_M2, with an exogenous U5."""
    covariates = [
        Var('U1', 'U', Normal()),
        Var('U5', 'U', Normal()),
        Var('L_O', 'L_O', Bernoulli(lambda covariates: expit(covariates.U1), uses='U1')),
        Var('L_M1', 'L_M', Normal(lambda covariates: .7 * covariates.U1, .5, uses='U1')),
        Var('L_M2', 'L_M', Bernoulli(lambda covariates: expit(1 - covariates.U1), uses='U1')),
    ]
    confounder_names = ('L_O', 'L_M1', 'L_M2')
    if missingness is None:
        missingness = {'R': Bernoulli(lambda covariates: expit(1 - covariates.L_O), uses='L_O')}
    if outcome is None:
        outcome = Bernoulli(
            lambda covariates: expit(
                -1 + covariates.A - 0.8 * covariates.L_M1 + covariates.L_O * covariates.L_M2
            ),
            uses=('A',) + confounder_names,
        )
    return Scenario(
        'small',
        covariates,
        exposure=Bernoulli(
            lambda covariates: expit(covariates.L_M1 - covariates.L_M2 + covariates.L_O),
            uses=confounder_names,
        ),
        outcome=outcome,
        structure=structure,
        missingness=missingness,
        check=check,
    )


class PaperScenarioTests(unittest.TestCase):
    def test_exact_truth_is_shared_and_matches_the_paper(self):
        # The paper's scenarios share the covariate and outcome models, so
        # E(Y^a) is the same in all of them; E(Y^1) is 0.288 in the paper.
        for target_exposure in (0, 1):
            first = SCENARIOS['I'].truth_details(target_exposure)['value']
            for name, scenario in PAPER_SCENARIOS.items():
                details = scenario.truth_details(target_exposure)
                with self.subTest(scenario=name, target_exposure=target_exposure):
                    self.assertEqual(details['method'], 'exact')
                    self.assertAlmostEqual(details['value'], first, places=12)
        self.assertAlmostEqual(SCENARIOS['I'].truth(1), .288, delta=.0005)

    def test_monte_carlo_truth_agrees_with_exact(self):
        scenario = SCENARIOS['I']
        variables = scenario._truth_variables()
        mc = scenario._monte_carlo_truth(1, variables, 2_000_000, 0, 500_000)
        self.assertLess(abs(mc['value'] - scenario.truth(1)), 4 * mc['mc_se'])
        self.assertLess(mc['mc_se'], 5e-4)

    def test_truth_ignores_unmeasured_variables_outside_the_outcome(self):
        names = {v.name for v in SCENARIOS['II']._truth_variables()}
        self.assertEqual(names, {'U1', 'U2', 'U3', 'L_M1', 'L_M2', 'L_O'})

    def test_diagnostics_missing_shares(self):
        # README: I about 31%; II A 21%, L_M 18%; III A 28%, L_M1 18%, L_M2 20%.
        expected = {'I': (.31, .31), 'II': (.21, .18), 'III': (.28, .18)}
        for name, (exposure_share, missing_confounder_1_share) in expected.items():
            d = SCENARIOS[name].diagnostics(n=200_000)
            self.assertAlmostEqual(d['missing_A'], exposure_share, delta=.015)
            self.assertAlmostEqual(d['missing_L_M1'], missing_confounder_1_share, delta=.015)
            self.assertLess(d['pi_A']['min'], d['pi_A']['max'])


class BuilderTests(unittest.TestCase):
    def test_shapes_and_roles(self):
        scenario = small_scenario()
        d = scenario.simulate(np.random.default_rng(0), 500)
        self.assertEqual(d.observed_confounders.shape, (500, 1))
        self.assertEqual(d.missing_confounders.shape, (500, 2))
        self.assertNotIn('U1',
                         d.meta['missing_confounder_names'] + d.meta['observed_confounder_names'])
        self.assertEqual(scenario.missing_confounder_names, ['L_M1', 'L_M2'])
        np.testing.assert_array_equal(d.exposure_observed, d.each_confounder_observed[:, 0])

    def test_continuous_covariate_gives_monte_carlo_truth(self):
        details = small_scenario().truth_details(1, n_mc=400_000)
        self.assertEqual(details['method'], 'monte_carlo')
        self.assertGreater(details['mc_se'], 0)
        # A large simulated sample with Y^1 drawn directly agrees.
        scenario = small_scenario()
        rng = np.random.default_rng(5)
        data = scenario.simulate(rng, 400_000).full
        covariates = dict(data, A=np.ones_like(data['A']))
        p = expit(-1 + 1 - .8 * covariates['L_M1'] + covariates['L_O'] * covariates['L_M2'])
        self.assertAlmostEqual(p.mean(), details['value'], delta=.003)

    def test_scenarios_are_callables(self):
        scenario = small_scenario()
        called = scenario(np.random.default_rng(3), 50)
        simulated = scenario.simulate(np.random.default_rng(3), 50)
        np.testing.assert_array_equal(called.outcome, simulated.outcome)

    def test_undeclared_dependency_is_caught_when_drawing(self):
        outcome = Bernoulli(lambda covariates: expit(covariates.A + covariates.L_M1), uses=('A',))
        scenario = small_scenario(outcome=outcome)
        with self.assertRaises(UndeclaredDependency):
            scenario.simulate(np.random.default_rng(0), 10)

    def test_covariate_cannot_use_a_later_variable(self):
        with self.assertRaises(ScenarioError):
            Scenario('bad', [Var('L_O', 'L_O', Bernoulli(.5, uses='L_M1')),
                             Var('L_M1', 'L_M', Bernoulli(.5))],
                     exposure=Bernoulli(.5), outcome=Bernoulli(.5),
                     structure='joint', missingness={'R': Bernoulli(.8)})

    def test_wrong_indicator_names_are_refused(self):
        with self.assertRaises(ScenarioError):
            small_scenario('B', missingness={'R_L': Bernoulli(.8), 'R_A': Bernoulli(.8)})

    def test_outcome_dependent_missingness_draws_outcome_first(self):
        scenario = small_scenario(
            missingness={'R': Bernoulli(lambda covariates: expit(1 - covariates.Y), uses='Y')},
            check=False,
        )
        self.assertTrue(scenario.y_first)
        d = scenario.simulate(np.random.default_rng(0), 50_000)
        # outcome = 1 rows are observed less often.
        self.assertLess(d.exposure_observed[d.outcome == 1].mean(),
                        d.exposure_observed[d.outcome == 0].mean())

    def test_custom_dist(self):
        covariates = [Var('L_O', 'L_O', Bernoulli(.5)),
                      Var('L_M1', 'L_M',
                          Custom(lambda rng, covariates: rng.exponential(size=covariates.n)))]
        scenario = Scenario(
            'custom',
            covariates,
            exposure=Bernoulli(0.5),
            outcome=Bernoulli(
                lambda covariates: expit(covariates.A - covariates.L_M1), uses=('A', 'L_M1')
            ),
            structure='joint',
            missingness={'R': Bernoulli(0.7)},
        )
        self.assertEqual(scenario.truth_details(1, n_mc=10_000)['method'], 'monte_carlo')


class IdentificationTests(unittest.TestCase):
    def test_paper_scenarios_pass(self):
        for scenario in SCENARIOS.values():
            scenario.check_identification()

    def test_outcome_may_not_use_U(self):
        outcome = Bernoulli(lambda covariates: expit(covariates.A + covariates.U1),
                            uses=('A', 'U1'))
        with self.assertRaises(IdentificationError):
            small_scenario(outcome=outcome)

    def test_joint_missingness_may_not_use_missing_variables(self):
        for uses in ('L_M1', 'A', 'U1'):
            with self.subTest(uses=uses), self.assertRaises(IdentificationError):
                small_scenario(missingness={'R': Bernoulli(.8, uses=uses)})
        small_scenario(missingness={'R': Bernoulli(.8, uses=('L_O', 'U5'))})

    def test_joint_missingness_may_not_use_outcome(self):
        with self.assertRaises(IdentificationError):
            small_scenario(missingness={'R': Bernoulli(.8, uses=('L_O', 'Y'))})

    def test_shared_unmeasured_cause_is_caught(self):
        # U0 -> U1 -> R and U0 -> L_M1: U1 is not an ancestor of L_M1.
        covariates = [Var('U0', 'U', Bernoulli(.5)),
                      Var('U1', 'U',
                          Bernoulli(lambda covariates: .1 + .8 * covariates.U0, uses='U0')),
                      Var('L_O', 'L_O', Bernoulli(.5)),
                      Var('L_M1', 'L_M',
                          Bernoulli(lambda covariates: .1 + .8 * covariates.U0, uses='U0'))]
        bad = Bernoulli(lambda covariates: .1 + .8 * covariates.U1, uses='U1')
        for structure, missingness in (('joint', {'R': bad}), ('A', {'R_L': bad, 'R_A': Bernoulli(.9)}),
                                       ('B', {'R_L1': bad, 'R_A': Bernoulli(.9)})):
            with self.subTest(structure=structure), self.assertRaises(IdentificationError):
                Scenario('bad', covariates, Bernoulli(.5), Bernoulli(.5, uses='L_M1'),
                         structure, missingness)

    def test_positivity_is_checked(self):
        scenario = small_scenario(missingness={'R': Bernoulli(lambda covariates: covariates.L_O,
                                                              uses='L_O')})
        with self.assertRaises(IdentificationError):
            scenario.simulate(np.random.default_rng(0), 10)

    def test_truth_without_outcome_covariates(self):
        scenario = small_scenario(outcome=Bernoulli(lambda covariates: .2 + .4 * covariates.A,
                                                    uses='A'))
        self.assertAlmostEqual(scenario.truth(1), .6)
        self.assertEqual(scenario.truth_details(1)['method'], 'exact')

    def test_I_A_confounder_missingness_must_be_MAR_given_observed_confounders(self):
        ok = {'R_L': Bernoulli(.8, uses=('L_O', 'U5')),
              'R_A': Bernoulli(.8, uses=('A', 'L_M1', 'R_L', 'U1'))}
        small_scenario('A', missingness=ok)
        for uses in ('L_M1', 'A', 'U1'):
            bad = dict(ok, R_L=Bernoulli(.8, uses=uses))
            with self.subTest(uses=uses), self.assertRaises(IdentificationError):
                small_scenario('A', missingness=bad)
        with self.assertRaises(IdentificationError):
            small_scenario('A', missingness=dict(ok, R_A=Bernoulli(.8, uses='Y')))

    def test_I_B_stage_missingness_may_use_earlier_missing_confounders_only(self):
        ok = {'R_L1': Bernoulli(.8, uses='L_O'),
              'R_L2': Bernoulli(.8, uses=('L_O', 'L_M1', 'R_L1')),
              'R_A': Bernoulli(.8, uses=('A', 'L_M2'))}
        small_scenario('B', missingness=ok)
        for name, uses in (('R_L1', 'L_M1'), ('R_L2', 'L_M2'), ('R_L1', 'R_L2')):
            bad = dict(ok, **{name: Bernoulli(.8, uses=uses)})
            with self.subTest(name=name, uses=uses), self.assertRaises(
                (IdentificationError, ScenarioError)
            ):
                small_scenario('B', missingness=bad)

    def test_probabilities_outside_0_1_raise(self):
        for p in (1.25, -.1, np.nan):
            for check in (True, False):
                scenario = small_scenario(outcome=Bernoulli(p), check=check)
                with self.subTest(p=p, check=check), self.assertRaises(ScenarioError):
                    scenario.truth(1)
                with self.subTest(p=p, check=check), self.assertRaises(ScenarioError):
                    scenario.simulate(np.random.default_rng(0), 10)

    def test_check_can_be_turned_off(self):
        scenario = small_scenario(missingness={'R': Bernoulli(.8, uses='L_M1')}, check=False)
        scenario.simulate(np.random.default_rng(0), 10)


if __name__ == '__main__':
    unittest.main()
