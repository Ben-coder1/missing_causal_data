"""Ten covariates at small n: room for flexible probability models to overfit.

Three shapes, the same in the exposure and the outcome:

    shape         generating logits
    linear        main effects only
    additive      a nonlinear function of each covariate, no interactions
    interactions  the linear main effects plus two-way and three-way products

Covariates (ten measured, one unmeasured factor U1 ~ N(0, 1)):
    L_O            ~ Ber(expit(0.5 U1))                     always observed
    L_M1 ... L_M5  = 0.5 U1 + sqrt(0.75) e_j, e_j ~ N(0, 1)  continuous, corr 0.25
    L_M6 ... L_M9  ~ Ber(expit(0.5 U1 + c_j))                binary

Linear predictors (logit scale), with
    lin(c) = 0.5 L_M1 - 0.5 L_M2 + 0.4 L_M3 - 0.4 L_M4 + 0.3 L_M5
             + 0.5 L_O - 0.4 L_M6 + 0.4 L_M7 - 0.3 L_M8 + 0.3 L_M9
    add(c) = 1.2 sin(1.5 L_M1) + 0.8 cos(1.5 L_M2) - 1{L_M3 > 0}
             + 0.6 min(|L_M4|, 2) - 0.7 1{L_M5 > 0.5} - 0.4
             + 0.5 L_O - 0.4 L_M6 + 0.4 L_M7 - 0.3 L_M8 + 0.3 L_M9
    int(c) = lin(c) + 0.6 L_M1 L_M2 - 0.8 L_M3 L_M6 + 0.8 L_O L_M7
             - 0.5 L_M4 L_M5 + 0.6 L_M1 L_M4 L_M8 - 0.3
    smooth(c) = 1.2 sin(L_M1 + L_M2) + 0.8 tanh(L_M3 L_M4)
             + 0.8 sin(L_M1) cos(L_M5) (2 L_M6 - 1) + 0.6 cos(L_M2 - L_M3) L_O
             + 0.5 L_O - 0.4 L_M6 + 0.4 L_M7 - 0.3 L_M8 + 0.3 L_M9 - 0.5
    risk(c)   = 1.5 sin(0.6 (L_M1 + L_M2 - L_M3 + L_M4 - L_M5 + L_O))
             - 0.4 L_M6 + 0.4 L_M7 - 0.3 L_M8 + 0.3 L_M9
    exposure   -0.2 + f(c)
    outcome    -0.5 + A + f(c) - 0.5 A L_M1
with f = lin, add, int, smooth or risk. smooth (higher-order interactions)
and risk (a smooth function of a six-covariate score, which no pairwise or
three-way spline can build) are for the large-n MLP study. Missingness is structure I (joint, as Scenario I):
R ~ L_O, intercept calibrated for about 30% of A missing in every shape.

Heavy-tailed variant (tails='t5'): the continuous covariates' noise is t
with 5 degrees of freedom, scaled to the same variance, so a few rows have
noticeable outliers; everything else is unchanged.

Names: 'K10-linear', 'K10-additive', 'K10-interactions', 'K10-smooth',
'K10-riskscore'; heavy-tailed 'K10t-linear', 'K10t-additive', 'K10t-interactions'.
"""

import numpy as np
from scipy.special import expit

from .builder import Bernoulli, Custom, Normal, Scenario, Var

SHAPES = ('linear', 'additive', 'interactions', 'smooth', 'riskscore')
LARGE_N_SHAPES = ('smooth', 'riskscore')
CONTINUOUS = tuple(f'L_M{j}' for j in range(1, 6))
BINARY = tuple(f'L_M{j}' for j in range(6, 10))
confounder_names = ('L_O',) + CONTINUOUS + BINARY
BINARY_SHIFT = dict(zip(BINARY, (0., -.5, .5, 0.)))

TAILS = ('normal', 't5')
T_DF = 5


def _t_noise(rng, covariates):
    """(n,) continuous covariate: 0.5 U1 plus t5 noise scaled to variance 0.75."""
    return .5 * covariates.U1 + np.sqrt(.75 * (T_DF - 2) / T_DF) * rng.standard_t(T_DF,
                                                                                  covariates.n)


def _covariates(tails):
    """The Var list: U1, L_O, L_M1-L_M5 (continuous; 'normal' or 't5' noise), L_M6-L_M9 (binary)."""
    if tails == 't5':
        continuous = [Var(name, 'L_M', Custom(_t_noise, uses=('U1',))) for name in CONTINUOUS]
    else:
        continuous = [Var(name, 'L_M',
                          Normal(lambda covariates: .5 * covariates.U1, np.sqrt(.75), uses=('U1',)))
                      for name in CONTINUOUS]
    return ([Var('U1', 'U', Normal()),
             Var('L_O', 'L_O',
                 Bernoulli(lambda covariates: expit(.5 * covariates.U1), uses=('U1',)))]
            + continuous
            + [Var(name, 'L_M',
                   Bernoulli(lambda covariates, s=shift: expit(.5 * covariates.U1 + s),
                             uses=('U1',)))
               for name, shift in BINARY_SHIFT.items()])


COVARIATES = _covariates('normal')


def _binary_part(covariates):
    """(n,) the L_O and binary L_M terms of every shape but riskscore; c maps names to arrays."""
    return (
        0.5 * covariates['L_O']
        - 0.4 * covariates['L_M6']
        + 0.4 * covariates['L_M7']
        - 0.3 * covariates['L_M8']
        + 0.3 * covariates['L_M9']
    )


def risk_index(covariates):
    """(n,) the six-covariate score inside the riskscore shape; c maps names to arrays."""
    return (
        covariates['L_M1']
        + covariates['L_M2']
        - covariates['L_M3']
        + covariates['L_M4']
        - covariates['L_M5']
        + covariates['L_O']
    )


def covariate_linear_predictor(covariates, shape):
    """f(c): the covariate part of both logits.

    Keyword arguments:
    c -- maps 'L_O' and 'L_M1'..'L_M9' to (n,) arrays (a view or a dict).
    shape -- one of SHAPES; any other value gives the linear shape.

    Returns:
    (n,) array on the logit scale.
    """
    if shape == 'additive':
        return (1.2 * np.sin(1.5 * covariates['L_M1']) + .8 * np.cos(1.5 * covariates['L_M2'])
                - 1. * (covariates['L_M3'] > 0) + .6 * np.minimum(np.abs(covariates['L_M4']), 2)
                - .7 * (covariates['L_M5'] > .5) + _binary_part(covariates) - .4)
    if shape == 'riskscore':
        return (
            1.5 * np.sin(0.6 * risk_index(covariates))
            - 0.4 * covariates['L_M6']
            + 0.4 * covariates['L_M7']
            - 0.3 * covariates['L_M8']
            + 0.3 * covariates['L_M9']
        )
    if shape == 'smooth':
        return (
            1.2 * np.sin(covariates['L_M1'] + covariates['L_M2'])
            + 0.8 * np.tanh(covariates['L_M3'] * covariates['L_M4'])
            + 0.8
            * np.sin(covariates['L_M1'])
            * np.cos(covariates['L_M5'])
            * (2 * covariates['L_M6'] - 1)
            + 0.6 * np.cos(covariates['L_M2'] - covariates['L_M3']) * covariates['L_O']
            + _binary_part(covariates)
            - 0.5
        )
    linear_predictor = (
        0.5 * covariates['L_M1']
        - 0.5 * covariates['L_M2']
        + 0.4 * covariates['L_M3']
        - 0.4 * covariates['L_M4']
        + 0.3 * covariates['L_M5']
        + _binary_part(covariates)
    )
    if shape == 'interactions':
        linear_predictor = linear_predictor + (
            0.6 * covariates['L_M1'] * covariates['L_M2']
            - 0.8 * covariates['L_M3'] * covariates['L_M6']
            + 0.8 * covariates['L_O'] * covariates['L_M7']
            - 0.5 * covariates['L_M4'] * covariates['L_M5']
            + 0.6 * covariates['L_M1'] * covariates['L_M4'] * covariates['L_M8']
            - 0.3
        )
    return linear_predictor


def outcome_linear_predictor(covariates, shape):
    """(n,) outcome logit: -0.5 + A + f(c) - 0.5 A L_M1; c also maps 'A'."""
    return (
        -0.5
        + covariates['A']
        + covariate_linear_predictor(covariates, shape)
        - 0.5 * covariates['A'] * covariates['L_M1']
    )


# Calibrated R intercepts (calibrate()): about 30% of A missing. R depends on
# L_O alone, whose law is the same in every shape, so one value serves all.
R_INTERCEPT = 1.704


def make_many_covariates(shape, tails='normal'):
    """Build a ten-covariate scenario (structure I, about 30% of A missing).

    Keyword arguments:
    shape -- one of SHAPES: 'linear', 'additive', 'interactions', 'smooth'
        or 'riskscore'. Unknown values raise ValueError.
    tails -- 'normal', or 't5' to draw the continuous covariates' noise from
        a t with 5 degrees of freedom, scaled to the same variance (a few
        outliers) (default 'normal').

    Returns:
    Scenario named 'K10-<shape>' ('K10t-<shape>' for t5), with meta
    'many_covariates' (the shape) and 'tails'.
    """
    if shape not in SHAPES:
        raise ValueError(f'Unknown shape {shape!r}; choose from {SHAPES}.')
    if tails not in TAILS:
        raise ValueError(f'Unknown tails {tails!r}; choose from {TAILS}.')
    exposure = Bernoulli(lambda covariates: expit(-.2 + covariate_linear_predictor(covariates,
                                                                                   shape)),
                         uses=confounder_names)
    outcome = Bernoulli(lambda covariates: expit(outcome_linear_predictor(covariates, shape)),
                        uses=('A',) + confounder_names)
    missingness = {'R': Bernoulli(lambda covariates: expit(R_INTERCEPT - 1.5 * covariates.L_O),
                                  uses='L_O')}
    name = f'K10-{shape}' if tails == 'normal' else f'K10t-{shape}'
    return Scenario(name, _covariates(tails), exposure, outcome, 'joint', missingness,
                    meta={'many_covariates': shape, 'tails': tails})


MANY_COVARIATE_SCENARIOS = {scenario.name: scenario for tails in TAILS for shape in SHAPES
                            for scenario in [make_many_covariates(shape, tails)]
                            if shape not in LARGE_N_SHAPES or tails == 'normal'}


def calibrate(n=400_000, seed=0):
    """Print the R intercept for 30% of A missing (brentq on simulated data).

    R depends on L_O alone, so one intercept serves every shape; R_INTERCEPT
    is restored afterwards, so copy the printed value into the source.

    Keyword arguments:
    n -- rows per simulated draw (default 400,000).
    seed -- seed of every draw (default 0).

    Returns:
    float, the intercept.
    """
    global R_INTERCEPT
    from scipy.optimize import brentq
    old = R_INTERCEPT

    def share(value):
        global R_INTERCEPT
        R_INTERCEPT = value
        return make_many_covariates('linear').diagnostics(n=n, seed=seed)['missing_A'] - .30
    try:
        value = brentq(share, -4, 8, xtol=1e-3)
    finally:
        R_INTERCEPT = old
    print('R_INTERCEPT', round(value, 3))
    return value
