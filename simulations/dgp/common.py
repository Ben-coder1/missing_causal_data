"""Pieces shared by every data-generating process (Web Appendix M)."""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ObservedData:
    """One simulated dataset in the shape TMLEA/TMLEB expect.

    Missing values are np.nan; the observation masks R_A and R_L are read off
    the NaNs, so a NaN must mean "not observed" and nothing else.

    Keyword arguments:
    outcome -- (n,) fully observed binary outcome Y (0./1. floats).
    exposure -- (n,) binary exposure A, np.nan where missing (R_A False).
    observed_confounders -- (n, n_observed_confounders) fully observed
        confounders L_O (one column in the paper's scenarios); never NaN.
    missing_confounders -- (n, n_missing_confounders) partially observed
        confounders L_M, np.nan where missing. Column
        order is the TMLE-B ordering: TMLE-B's stage k uses column k only on
        rows with columns 0..k-1 observed (a column can be observed while an
        earlier one is missing; the cumulative masks drop those rows).
    full -- the complete data before masking, for debugging and truth: every
        drawn variable by name (covariates, U's, A, Y, the indicators), plus
        R_A (n,) and R_L (n, q) boolean masks. Empty in subsets
        (default {}).
    meta -- scenario facts the estimators and working models need, from
        Scenario.meta: 'scenario', 'identification' ('joint', 'A' or 'B'),
        'observed_confounder_names', 'missing_confounder_names', and
        'lm1_col'/'lm2_col' (positions in missing_confounders of
        the paper's L_M1 and L_M2, when present), plus any family metadata
        (default {}).
    """
    outcome: np.ndarray
    exposure: np.ndarray
    observed_confounders: np.ndarray
    missing_confounders: np.ndarray
    full: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    @property
    def n(self):
        """Number of rows (the sample size)."""
        return len(self.outcome)

    def subset(self, index):
        """Rows `index` as a new ObservedData, e.g. a bootstrap resample.

        Keyword arguments:
        index -- integer row positions (repeats allowed, as in a bootstrap
            resample) or an (n,) boolean mask.

        Returns:
        ObservedData with the selected rows of outcome, exposure,
        observed_confounders and missing_confounders, the same
        meta, and an empty full (the complete data are not resampled).
        """
        return ObservedData(
            outcome=self.outcome[index], exposure=self.exposure[index],
            observed_confounders=self.observed_confounders[index],
            missing_confounders=self.missing_confounders[index], full={}, meta=self.meta,
        )

    @property
    def exposure_observed(self):
        """(n,) boolean mask: True where exposure is observed."""
        return ~np.isnan(self.exposure)

    @property
    def each_confounder_observed(self):
        """(n, n_missing_confounders) boolean mask: True where each missing_confounders column
        is observed (not cumulative)."""
        return ~np.isnan(self.missing_confounders)

