"""Pieces shared by every data-generating process (Web Appendix M)."""

from dataclasses import dataclass, field

import numpy as np
from scipy.special import expit


@dataclass
class ObservedData:
    """One simulated dataset in the shape TMLEA/TMLEB expect.

    Y: (n,) fully observed binary outcome.
    A: (n,) binary exposure, np.nan where missing.
    L_O: (n, 1) fully observed confounder.
    L_M: (n, q) partially observed confounders, np.nan where missing. Column
        order is the TMLE-B ordering.
    full: the complete data and observation indicators, for debugging/truth.
    meta: scenario facts estimators need, e.g. which L_M column is the
        paper's L_M1 (lets a DGP reorder the L_M columns).
    """
    Y: np.ndarray
    A: np.ndarray
    L_O: np.ndarray
    L_M: np.ndarray
    full: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    @property
    def n(self):
        return len(self.Y)

    def subset(self, index):
        """Rows `index` (e.g. a bootstrap resample) as a new ObservedData."""
        return ObservedData(
            Y=self.Y[index], A=self.A[index], L_O=self.L_O[index],
            L_M=self.L_M[index], full={}, meta=self.meta,
        )

    @property
    def R_A(self):
        return ~np.isnan(self.A)

    @property
    def R_L(self):
        return ~np.isnan(self.L_M)


def bernoulli(rng, p):
    return (rng.random(np.shape(p)) < p).astype(float)


def generate_covariates(rng, n):
    """U1-U3 ~ Ber(0.5); L_M1, L_M2, L_O as in Web Appendix M."""
    U1, U2, U3 = (bernoulli(rng, np.full(n, .5)) for _ in range(3))
    L_M1 = bernoulli(rng, expit(1 - 4 * U1 + U2))
    L_M2 = bernoulli(rng, expit(1 + 3 * U1 - 2 * U2))
    L_O = bernoulli(rng, expit(U1 - U3))
    return {'U1': U1, 'U2': U2, 'U3': U3, 'L_M1': L_M1, 'L_M2': L_M2, 'L_O': L_O}


def outcome_probability(A, L_M1, L_M2, L_O):
    """P(Y = 1 | A, L), the same in every scenario."""
    return expit(-1 + A - L_M1 - L_M2 - 2 * L_M1 * L_M2 + L_O - 2 * L_M1 * L_O)


def generate_outcome(rng, A, L_M1, L_M2, L_O):
    return bernoulli(rng, outcome_probability(A, L_M1, L_M2, L_O))
