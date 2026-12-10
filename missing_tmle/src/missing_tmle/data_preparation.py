"""Small helpers for preparing TMLE-A and TMLE-B inputs."""

import numpy as np
import pandas as pd


def split_confounders(confounders):
    """Split confounder columns into observed_confounders and missing_confounders.

    exposure column belongs to missing_confounders if ANY entry is missing
    (including a column that is entirely missing). Rows and column order are preserved; nothing is
    imputed or dropped. Missingness uses pandas.isna (NaN, None, pd.NA, NaT); by
    default infinity is not classified as missing. This does not encode categorical variables.

    Example:
        observed_confounders, missing_confounders =
        split_confounders(data[['age', 'income', 'education']])

    Keyword arguments:
    confounders -- the confounders only, excluding exposure and outcome: a DataFrame, a 2D
        array-like with one column per confounder, or a 1D array-like for a
        single confounder.

    Returns:
    observed_confounders -- the columns with no missing entries.
    missing_confounders -- the columns with at least one missing entry.
        Both are DataFrames (keeping column names and index) for DataFrame
        input, and 2D NumPy arrays otherwise. A group with no columns has
        shape (n, 0).
    """
    if isinstance(confounders, pd.DataFrame):
        partially_missing = confounders.isna().any(axis=0).to_numpy()
        observed_confounders = confounders.loc[:, ~partially_missing].copy()
        missing_confounders = confounders.loc[:, partially_missing].copy()
    else:
        confounders = np.asarray(confounders)
        if confounders.ndim == 1:
            confounders = confounders[:, None]
        if confounders.ndim != 2:
            raise ValueError('confounders must be a table or a 1D/2D array.')
        partially_missing = pd.isna(confounders).any(axis=0)
        observed_confounders = confounders[:, ~partially_missing].copy()
        missing_confounders = confounders[:, partially_missing].copy()
    return observed_confounders, missing_confounders
