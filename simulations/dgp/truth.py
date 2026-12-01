"""Exact E(Y^a) by enumerating the binary covariates.

Y depends on U1-U3 only through L, and every scenario shares the covariate
and outcome models, so the truth is the same for all of them:
    E(Y^a) = sum over (U1, U2, U3, L) of P(Y=1 | A=a, L) p(L | U) p(U).
"""

import itertools

from scipy.special import expit

from .common import outcome_probability


def true_mean_potential_outcome(a=1):
    total = 0.
    for u1, u2, u3 in itertools.product((0, 1), repeat=3):
        p_u = .125
        p1 = expit(1 - 4 * u1 + u2)
        p2 = expit(1 + 3 * u1 - 2 * u2)
        po = expit(u1 - u3)
        for lm1, lm2, lo in itertools.product((0, 1), repeat=3):
            p_l = ((p1 if lm1 else 1 - p1) * (p2 if lm2 else 1 - p2)
                   * (po if lo else 1 - po))
            total += p_u * p_l * outcome_probability(a, lm1, lm2, lo)
    return float(total)


TRUTH = {1: true_mean_potential_outcome(1), 0: true_mean_potential_outcome(0)}
