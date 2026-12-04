"""Step 4 data-generating families D1-D4 and the stress dials.

Four families cross {linear, nonlinear} pi models with {linear, nonlinear}
outcome, on one set of covariates with a continuous confounder:

    family   generating predictors    outcome
             (exposure, missingness)
    D1       linear                   linear
    D2       nonlinear                linear
    D3       linear                   nonlinear
    D4       nonlinear                nonlinear

Covariates (same in every family):
    U1, U2 ~ N(0, 1), U3 ~ Ber(0.5)                    unmeasured
    L_O  ~ Ber(expit(U1 - U3))                          always observed
    L_M2 ~ Ber(expit(1 + 1.5 U1 - U2))                  can be missing (binary)
    L_M1 = 0.7 U1 - 0.5 U2 + 0.5 e,  e ~ N(0, 1)        can be missing (continuous)
L_M is ordered (L_M2, L_M1): the binary one first, so TMLE-B's backward
regression on (L_O, first L_M) still has only binary inputs.

Linear predictors (logit scale):
    exposure, linear      -0.5 + 0.8 L_M1 - L_M2 + L_O
    exposure, nonlinear   -0.5 + 1.2 sin(1.5 L_M1) - L_M2 + L_O + 0.7 L_M1 L_M2
    outcome, linear       -1 + A - 0.8 L_M1 - L_M2 + L_O - L_M1 L_O
    outcome, nonlinear    -1 + A - 0.8 L_M1 + 0.6 L_M1^2 - L_M2 + L_O
                          - 1.5 1{L_M1 > 0} L_M2 + 0.5 A L_M1

Each family comes in the paper's three missingness structures, with the
paper's scenario as the template:
    'I'   joint:  R ~ L_O                                       (as Scenario I)
    'IA'  I_A:    R_L ~ U5, U6, L_O;  R_A ~ U4, U5, A, L, R_L    (as Scenario II)
    'IB'  I_B:    R_L1 (L_M2) ~ U5, U6, L_O;
                  R_L2 (L_M1) ~ U5, U6, L_O, L_M2;
                  R_A ~ U4, U5, A, L, R_L1, R_L2                 (as Scenario III)
In IA and IB the exposure also gets the paper's + 3 U4 + U6 (U4-U6 ~ N(0, 1)).
With nonlinear missingness (by default in D2 and D4) R_A adds
-1.5 1{|L_M1| > 1} (extreme L_M1 is missing A more often) and R_L2 adds
1.5 L_O L_M2. make_family(..., missingness='linear' or 'nonlinear') sets the
missingness shape apart from the exposure's (IA and IB only: R in structure
I depends on L_O alone). Intercepts are
calibrated (tests/test_families.py checks): about 30% of A missing in every
scenario, and in IA/IB about 20% of each L_M.

Stress dials (on D2 in structure I):
    positivity      the exposure's linear predictor x gamma, gamma = 1, 2, 3
    missingness     R's intercept shifted for about 15%, 30%, 50% of A missing
    sample size     the step4_n study, over SAMPLE_SIZES (no DGP change)
Missingness shape (IA and IB): D1 with nonlinear missingness ('D1-IA-nlmiss',
'D1-IB-nlmiss') and D2 with linear missingness ('D2-IA-linmiss',
'D2-IB-linmiss'), so exposure and missingness shapes can be crossed.

"Linear" describes the generating logits given L and the U's. In IA and IB
the pi models the methods fit average over U4-U6 (and selection), so they
are not exactly linear in L even in D1 and D3.

Names: 'D2-I', 'D2-IA', 'D2-IB'; dials 'D2-I-pos2', 'D2-I-pos3',
'D2-I-miss15', 'D2-I-miss50' (gamma 1 and 30% missing are 'D2-I' itself).
Use make_family() for any other combination.
"""

import numpy as np
from scipy.special import expit

from .builder import Bernoulli, Normal, Scenario, Var

FAMILIES = {   # family: (nonlinear exposure and, by default, missingness; nonlinear outcome)
    'D1': (False, False),
    'D2': (True, False),
    'D3': (False, True),
    'D4': (True, True),
}
STRUCTURES = {'I': 'joint', 'IA': 'A', 'IB': 'B'}
POSITIVITY_GAMMAS = (1, 2, 3)
MISSING_SHARES = (.15, .30, .50)
SAMPLE_SIZES = (500, 1000, 2500, 5000, 10000)

L = ('L_O', 'L_M1', 'L_M2')

COVARIATES = [
    Var('U1', 'U', Normal()),
    Var('U2', 'U', Normal()),
    Var('U3', 'U', Bernoulli(.5)),
    Var('L_O', 'L_O', Bernoulli(lambda c: expit(c.U1 - c.U3), uses=('U1', 'U3'))),
    Var('L_M2', 'L_M', Bernoulli(lambda c: expit(1 + 1.5 * c.U1 - c.U2), uses=('U1', 'U2'))),
    Var('L_M1', 'L_M', Normal(lambda c: .7 * c.U1 - .5 * c.U2, .5, uses=('U1', 'U2'))),
]
UNMEASURED = [Var(name, 'U', Normal()) for name in ('U4', 'U5', 'U6')]


# ------------------------------------------------------ linear predictors
def exposure_eta(c, nonlinear):
    if nonlinear:
        return (-.5 + 1.2 * np.sin(1.5 * c.L_M1) - c.L_M2 + c.L_O
                + .7 * c.L_M1 * c.L_M2)
    return -.5 + .8 * c.L_M1 - c.L_M2 + c.L_O


def outcome_eta(c, nonlinear):
    if nonlinear:
        return (-1 + c.A - .8 * c.L_M1 + .6 * c.L_M1 ** 2 - c.L_M2 + c.L_O
                - 1.5 * (c.L_M1 > 0) * c.L_M2 + .5 * c.A * c.L_M1)
    return -1 + c.A - .8 * c.L_M1 - c.L_M2 + c.L_O - c.L_M1 * c.L_O


def _r_a_eta(c, nonlinear):
    """The L part of R_A's linear predictor."""
    eta = c.L_O + .5 * c.L_M1 - c.L_M2
    if nonlinear:
        eta = eta - 1.5 * (np.abs(c.L_M1) > 1)
    return eta


# Calibrated intercepts (see calibrate() and tests/test_families.py).
# R (joint): intercept for 30% of A missing; MISSING_SHIFT moves it to 15%/50%.
INTERCEPTS = {
    # (nonlinear exposure, nonlinear missingness, structure): {indicator: intercept}
    (False, False, 'I'): {'R': 1.553},
    (True, True, 'I'): {'R': 1.553},
    (False, False, 'IA'): {'R_L': 1.367, 'R_A': 0.788},
    (True, True, 'IA'): {'R_L': 1.367, 'R_A': 1.252},
    (False, True, 'IA'): {'R_L': 1.367, 'R_A': 1.282},
    (True, False, 'IA'): {'R_L': 1.367, 'R_A': 0.765},
    (False, False, 'IB'): {'R_L1': 1.367, 'R_L2': 2.051, 'R_A': 1.603},
    (True, True, 'IB'): {'R_L1': 1.367, 'R_L2': 1.790, 'R_A': 2.062},
    (False, True, 'IB'): {'R_L1': 1.367, 'R_L2': 1.790, 'R_A': 2.082},
    (True, False, 'IB'): {'R_L1': 1.367, 'R_L2': 2.051, 'R_A': 1.575},
}
MISSING_SHIFT = {.15: 0.971, .30: 0.0, .50: -0.966}


def make_family(family, structure, gamma=1., missing_share=.30, name=None, missingness=None):
    """Build family D1-D4 in structure 'I', 'IA' or 'IB'.

    gamma scales the exposure's linear predictor (positivity dial).
    missing_share sets the share of A missing, through R's intercept
    (structure I only; one of MISSING_SHARES).
    missingness is 'linear' or 'nonlinear' (IA and IB only); None follows
    the family (nonlinear in D2 and D4).
    """
    if family not in FAMILIES:
        raise ValueError(f'Unknown family {family!r}; choose from {list(FAMILIES)}.')
    if structure not in STRUCTURES:
        raise ValueError(f'Unknown structure {structure!r}; choose from {list(STRUCTURES)}.')
    nonlinear_pi, nonlinear_outcome = FAMILIES[family]
    if missingness not in (None, 'linear', 'nonlinear'):
        raise ValueError(f"missingness must be 'linear' or 'nonlinear'; got {missingness!r}.")
    if structure == 'I' and missingness is not None:
        raise ValueError("Structure I's R depends on L_O only, so it has no missingness shape.")
    nonlinear_r = nonlinear_pi if missingness is None else missingness == 'nonlinear'
    b = INTERCEPTS[(nonlinear_pi, nonlinear_r, structure)]
    if missing_share != .30:
        if structure != 'I' or missing_share not in MISSING_SHIFT:
            raise ValueError(f'missing_share must be one of {MISSING_SHARES}, in structure I.')

    outcome = Bernoulli(lambda c: expit(outcome_eta(c, nonlinear_outcome)), uses=('A',) + L)

    if structure == 'I':
        covariates = COVARIATES
        exposure = Bernoulli(lambda c: expit(gamma * exposure_eta(c, nonlinear_pi)), uses=L)
        r0 = b['R'] + MISSING_SHIFT[missing_share]
        indicators = {'R': Bernoulli(lambda c: expit(r0 - 1.5 * c.L_O), uses='L_O')}
    else:
        covariates = COVARIATES + UNMEASURED
        exposure = Bernoulli(
            lambda c: expit(gamma * exposure_eta(c, nonlinear_pi) + 3 * c.U4 + c.U6),
            uses=L + ('U4', 'U6'))
        r_l = Bernoulli(lambda c: expit(b.get('R_L', b.get('R_L1')) + c.U5 - c.U6 + 1.5 * c.L_O),
                        uses=('U5', 'U6', 'L_O'))
        if structure == 'IA':
            indicators = {
                'R_L': r_l,
                'R_A': Bernoulli(lambda c: expit(b['R_A'] + 2 * c.U4 - c.U5 + c.A
                                                 + _r_a_eta(c, nonlinear_r) + c.R_L),
                                 uses=('U4', 'U5', 'A', 'R_L') + L),
            }
        else:
            def r_l2(c):
                eta = b['R_L2'] + c.U5 - c.U6 + 1.5 * c.L_O - c.L_M2
                if nonlinear_r:
                    eta = eta + 1.5 * c.L_O * c.L_M2
                return expit(eta)
            indicators = {
                'R_L1': r_l,
                'R_L2': Bernoulli(r_l2, uses=('U5', 'U6', 'L_O', 'L_M2')),
                'R_A': Bernoulli(lambda c: expit(b['R_A'] + 2 * c.U4 - c.U5 + c.A
                                                 + _r_a_eta(c, nonlinear_r)
                                                 + c.R_L1 - c.R_L2),
                                 uses=('U4', 'U5', 'A', 'R_L1', 'R_L2') + L),
            }

    if name is None:
        name = f'{family}-{structure}'
        if missingness is not None and nonlinear_r != nonlinear_pi:
            name += '-nlmiss' if nonlinear_r else '-linmiss'
    return Scenario(name, covariates, exposure, outcome, STRUCTURES[structure], indicators,
                    meta={'family': family, 'gamma': gamma, 'missing_share': missing_share,
                          'nonlinear_exposure': nonlinear_pi, 'nonlinear_missingness': nonlinear_r and structure != 'I',
                          'nonlinear_outcome': nonlinear_outcome})


def _registry():
    scenarios = {}
    for family in FAMILIES:
        for structure in STRUCTURES:
            sc = make_family(family, structure)
            scenarios[sc.name] = sc
    for gamma in POSITIVITY_GAMMAS[1:]:
        sc = make_family('D2', 'I', gamma=gamma, name=f'D2-I-pos{gamma}')
        scenarios[sc.name] = sc
    for share in (.15, .50):
        sc = make_family('D2', 'I', missing_share=share, name=f'D2-I-miss{round(100 * share)}')
        scenarios[sc.name] = sc
    for family, shape in (('D1', 'nonlinear'), ('D2', 'linear')):
        for structure in ('IA', 'IB'):
            sc = make_family(family, structure, missingness=shape)
            scenarios[sc.name] = sc
    return scenarios


FAMILY_SCENARIOS = _registry()


def calibrate(n=400_000, seed=0, keys=None):
    """Print the intercepts that hit the target missing shares (for
    INTERCEPTS and MISSING_SHIFT). Bisection on simulated data. keys limits
    it to some INTERCEPTS entries, e.g. [(False, True, 'IA')]."""
    from scipy.optimize import brentq
    targets = {'R': ('missing_A', .30), 'R_L': ('missing_L_M1', .20),
               'R_L1': ('missing_L_M2', .20), 'R_L2': ('missing_L_M1', .20),
               'R_A': ('missing_A', .30)}

    def make(key):
        nl_exposure, nl_missing, structure = key
        family = 'D2' if nl_exposure else 'D1'
        shape = None if nl_missing == nl_exposure else ('nonlinear' if nl_missing else 'linear')
        return make_family(family, structure, missingness=shape)

    def share(key, indicator, value, field):
        old = INTERCEPTS[key][indicator]
        INTERCEPTS[key][indicator] = value
        try:
            return make(key).diagnostics(n=n, seed=seed)[field]
        finally:
            INTERCEPTS[key][indicator] = old

    out = {}
    for key in INTERCEPTS if keys is None else keys:
        found = {}
        for indicator in INTERCEPTS[key]:      # in draw order: R_A last
            field, target = targets[indicator]
            found[indicator] = brentq(lambda v: share(key, indicator, v, field) - target,
                                      -4, 8, xtol=1e-3)
            INTERCEPTS[key][indicator] = found[indicator]
        out[key] = found
        print(key, {k: round(v, 3) for k, v in found.items()})
    if keys is None:
        base = out[(True, True, 'I')]['R']
        for target in (.15, .50):
            v = brentq(lambda v: share((True, True, 'I'), 'R', v, 'missing_A') - target,
                       -3, 8, xtol=1e-3)
            print('MISSING_SHIFT', target, round(v - base, 3))
    return out
