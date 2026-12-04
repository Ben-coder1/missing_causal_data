"""The original hand-written Scenarios I-III, kept only as a reference for
tests/test_builder.py (the builder versions must draw identical data)."""

import numpy as np
from scipy.special import expit

from dgp.common import ObservedData, bernoulli, generate_covariates, generate_outcome


def _package(cov, A, Y, A_observed, L_M_columns, L_M_observed, meta, extra):
    L_M = np.column_stack([cov[name] for name in L_M_columns])
    L_M_obs = L_M.copy()
    L_M_obs[~L_M_observed] = np.nan
    A_obs = np.where(A_observed, A, np.nan)
    full = dict(cov, A=A, Y=Y, R_A=A_observed, R_L=L_M_observed, **extra)
    return ObservedData(Y=Y, A=A_obs, L_O=cov['L_O'][:, None], L_M=L_M_obs,
                        full=full, meta=meta)


def scenario_I(rng, n):
    """Scenario I: simultaneous missingness of {A, L_M} under MAR."""
    cov = generate_covariates(rng, n)
    A = bernoulli(rng, expit(-1 + cov['L_M1'] - 2 * cov['L_M2'] + 2 * cov['L_O']))
    R = bernoulli(rng, expit(2 - 2 * cov['L_O'])).astype(bool)
    Y = generate_outcome(rng, A, cov['L_M1'], cov['L_M2'], cov['L_O'])
    return _package(cov, A, Y, R, ['L_M1', 'L_M2'], np.column_stack((R, R)),
                    {'scenario': 'I', 'identification': 'joint',
                     'lm1_col': 0, 'lm2_col': 1}, {'R': R})


def _unmeasured(rng, n):
    return {name: rng.standard_normal(n) for name in ('U4', 'U5', 'U6')}


def scenario_II(rng, n):
    """Scenario II: separate R_A and joint R_L, satisfying I_A."""
    cov = generate_covariates(rng, n)
    U = _unmeasured(rng, n)
    LO, LM1, LM2 = cov['L_O'], cov['L_M1'], cov['L_M2']
    A = bernoulli(rng, expit(-1 + LM1 - 2 * LM2 + LO + 3 * U['U4'] + U['U6']))
    R_L = bernoulli(rng, expit(1 + U['U5'] - U['U6'] + 3 * LO))
    R_A = bernoulli(rng, expit(.5 + 2 * U['U4'] - U['U5'] + A + 3 * LO
                               + LM1 - LM2 + R_L))
    Y = generate_outcome(rng, A, LM1, LM2, LO)
    R_L = R_L.astype(bool)
    return _package(cov, A, Y, R_A.astype(bool), ['L_M1', 'L_M2'],
                    np.column_stack((R_L, R_L)),
                    {'scenario': 'II', 'identification': 'A',
                     'lm1_col': 0, 'lm2_col': 1}, U)


def scenario_III(rng, n):
    """Scenario III: separate R_A, R_L1, R_L2, satisfying I_B."""
    cov = generate_covariates(rng, n)
    U = _unmeasured(rng, n)
    LO, LM1, LM2 = cov['L_O'], cov['L_M1'], cov['L_M2']
    A = bernoulli(rng, expit(-1 + LM1 - 2 * LM2 + LO + 3 * U['U4'] + U['U6']))
    R_L1 = bernoulli(rng, expit(1 + U['U5'] - U['U6'] + 3 * LO))
    R_L2 = bernoulli(rng, expit(2 + U['U5'] - U['U6'] + 3 * LO - 2 * LM1))
    R_A = bernoulli(rng, expit(.5 + 2 * U['U4'] - U['U5'] + A + 3 * LO
                               + LM1 - LM2 + R_L1 - R_L2))
    Y = generate_outcome(rng, A, LM1, LM2, LO)
    return _package(cov, A, Y, R_A.astype(bool), ['L_M1', 'L_M2'],
                    np.column_stack((R_L1, R_L2)).astype(bool),
                    {'scenario': 'III', 'identification': 'B',
                     'lm1_col': 0, 'lm2_col': 1}, U)


LEGACY = {
    'I': scenario_I,
    'II': scenario_II,
    'III': scenario_III,
}
