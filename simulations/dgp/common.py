"""Pieces shared by every data-generating process (Web Appendix M)."""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ObservedData:
    """One simulated dataset in the shape TMLEA/TMLEB expect.

    Missing values are np.nan; the observation masks R_A and R_L are read off
    the NaNs, so a NaN must mean "not observed" and nothing else.

    Keyword arguments:
    Y -- (n,) fully observed binary outcome (0./1. floats).
    A -- (n,) binary exposure, np.nan where missing (R_A False).
    L_O -- (n, p) fully observed confounders (p = 1 in the paper's scenarios);
        never NaN.
    L_M -- (n, q) partially observed confounders, np.nan where missing. Column
        order is the TMLE-B ordering: TMLE-B's stage k uses column k only on
        rows with columns 0..k-1 observed (a column can be observed while an
        earlier one is missing; the cumulative masks drop those rows).
    full -- the complete data before masking, for debugging and truth: every
        drawn variable by name (covariates, U's, A, Y, the indicators), plus
        R_A (n,) and R_L (n, q) boolean masks. Empty in subsets
        (default {}).
    meta -- scenario facts the estimators and working models need, from
        Scenario.meta: 'scenario', 'identification' ('joint', 'A' or 'B'),
        'L_O_names', 'L_M_names', and 'lm1_col'/'lm2_col' (positions in L_M of
        the paper's L_M1 and L_M2, when present), plus any family metadata
        (default {}).
    """
    Y: np.ndarray
    A: np.ndarray
    L_O: np.ndarray
    L_M: np.ndarray
    full: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    @property
    def n(self):
        """Number of rows (the sample size)."""
        return len(self.Y)

    def subset(self, index):
        """Rows `index` as a new ObservedData, e.g. a bootstrap resample.

        Keyword arguments:
        index -- integer row positions (repeats allowed, as in a bootstrap
            resample) or an (n,) boolean mask.

        Returns:
        ObservedData with the selected rows of Y, A, L_O and L_M, the same
        meta, and an empty full (the complete data are not resampled).
        """
        return ObservedData(
            Y=self.Y[index], A=self.A[index], L_O=self.L_O[index],
            L_M=self.L_M[index], full={}, meta=self.meta,
        )

    @property
    def R_A(self):
        """(n,) boolean mask: True where A is observed."""
        return ~np.isnan(self.A)

    @property
    def R_L(self):
        """(n, q) boolean mask: True where each L_M column is observed (not cumulative)."""
        return ~np.isnan(self.L_M)

