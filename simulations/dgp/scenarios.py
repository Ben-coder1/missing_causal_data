"""The paper's Scenarios I-III (Web Appendix M), built with the scenario builder.

Only the main paper's Scenarios I-III (Table 3) are implemented; the
supplement-only studies M.1 and M.2 are out of scope.

Each scenario is a builder.Scenario: call it as scenario(rng, n) to get an
ObservedData. The variables are listed in the order the original
hand-written functions drew them, so the same seed gives the same datasets
as before (tests/test_builder.py checks this).

To add a data-generating process, build a Scenario from its true
nuisances (see dgp/builder.py) and add it to SCENARIOS.

meta keys (set by the builder):
    identification: which identifying assumption the scenario satisfies
        ('joint' = Scenario I's simultaneous MAR, 'A' = I_A, 'B' = I_B).
        Methods use it to pick the matching ICE/IPW/TMLE variant.
    lm1_col, lm2_col: positions in L_M of the paper's L_M1 and L_M2, used by
        the correct and misspecified model formulas.
"""

from scipy.special import expit

from .builder import Bernoulli, Normal, Scenario, Var

# Shared covariates: U1-U3 ~ Ber(0.5); L_M1, L_M2, L_O depend on the U's.
PAPER_COVARIATES = [
    Var('U1', 'U', Bernoulli(.5)),
    Var('U2', 'U', Bernoulli(.5)),
    Var('U3', 'U', Bernoulli(.5)),
    Var('L_M1', 'L_M',
        Bernoulli(lambda covariates: expit(1 - 4 * covariates.U1 + covariates.U2),
                  uses=('U1', 'U2'))),
    Var('L_M2', 'L_M',
        Bernoulli(lambda covariates: expit(1 + 3 * covariates.U1 - 2 * covariates.U2),
                  uses=('U1', 'U2'))),
    Var('L_O', 'L_O',
        Bernoulli(lambda covariates: expit(covariates.U1 - covariates.U3), uses=('U1', 'U3'))),
]

# Unmeasured U4-U6 ~ N(0, 1) of Scenarios II and III.
UNMEASURED = [Var(name, 'U', Normal()) for name in ('U4', 'U5', 'U6')]

# P(Y = 1 | A, L), the same in every scenario.
PAPER_OUTCOME = Bernoulli(
    lambda covariates: expit(
        -1
        + covariates.A
        - covariates.L_M1
        - covariates.L_M2
        - 2 * covariates.L_M1 * covariates.L_M2
        + covariates.L_O
        - 2 * covariates.L_M1 * covariates.L_O
    ),
    uses=('A', 'L_M1', 'L_M2', 'L_O'),
)

_L = ('L_O', 'L_M1', 'L_M2')

scenario_I = Scenario(
    'I',
    covariates=PAPER_COVARIATES,
    exposure=Bernoulli(
        lambda covariates: expit(-1 + covariates.L_M1 - 2 * covariates.L_M2 + 2 * covariates.L_O),
        uses=_L,
    ),
    outcome=PAPER_OUTCOME,
    structure='joint',
    missingness={'R': Bernoulli(lambda covariates: expit(2 - 2 * covariates.L_O), uses='L_O')},
)

_EXPOSURE_II_III = Bernoulli(
    lambda covariates: expit(
        -1
        + covariates.L_M1
        - 2 * covariates.L_M2
        + covariates.L_O
        + 3 * covariates.U4
        + covariates.U6
    ),
    uses=_L + ('U4', 'U6'),
)

scenario_II = Scenario(
    'II',
    covariates=PAPER_COVARIATES + UNMEASURED,
    exposure=_EXPOSURE_II_III,
    outcome=PAPER_OUTCOME,
    structure='A',
    missingness={
        'R_L': Bernoulli(
            lambda covariates: expit(1 + covariates.U5 - covariates.U6 + 3 * covariates.L_O),
            uses=('U5', 'U6', 'L_O'),
        ),
        'R_A': Bernoulli(
            lambda covariates: expit(
                0.5
                + 2 * covariates.U4
                - covariates.U5
                + covariates.A
                + 3 * covariates.L_O
                + covariates.L_M1
                - covariates.L_M2
                + covariates.R_L
            ),
            uses=('U4', 'U5', 'A', 'R_L') + _L,
        ),
    },
)

scenario_III = Scenario(
    'III',
    covariates=PAPER_COVARIATES + UNMEASURED,
    exposure=_EXPOSURE_II_III,
    outcome=PAPER_OUTCOME,
    structure='B',
    missingness={
        'R_L1': Bernoulli(
            lambda covariates: expit(1 + covariates.U5 - covariates.U6 + 3 * covariates.L_O),
            uses=('U5', 'U6', 'L_O'),
        ),
        'R_L2': Bernoulli(
            lambda covariates: expit(
                2 + covariates.U5 - covariates.U6 + 3 * covariates.L_O - 2 * covariates.L_M1
            ),
            uses=('U5', 'U6', 'L_O', 'L_M1'),
        ),
        'R_A': Bernoulli(
            lambda covariates: expit(
                0.5
                + 2 * covariates.U4
                - covariates.U5
                + covariates.A
                + 3 * covariates.L_O
                + covariates.L_M1
                - covariates.L_M2
                + covariates.R_L1
                - covariates.R_L2
            ),
            uses=('U4', 'U5', 'A', 'R_L1', 'R_L2') + _L,
        ),
    },
)

PAPER_SCENARIOS = {
    'I': scenario_I,
    'II': scenario_II,
    'III': scenario_III,
}

# The D1-D4 families and the stress dials (dgp/families.py).
from .families import FAMILY_SCENARIOS  # noqa: E402
# Ten covariates at small n (dgp/many_covariates.py).
from .many_covariates import MANY_COVARIATE_SCENARIOS  # noqa: E402

SCENARIOS = {**PAPER_SCENARIOS, **FAMILY_SCENARIOS, **MANY_COVARIATE_SCENARIOS}
