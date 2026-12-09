"""Pieces shared by every data-generating process (Web Appendix M)."""

from dataclasses import dataclass, field

import numpy as np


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

