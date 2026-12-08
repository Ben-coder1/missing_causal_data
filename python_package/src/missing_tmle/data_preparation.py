"""Small helpers for preparing TMLE-A and TMLE-B inputs."""

import numpy as np
import pandas as pd


def split_confounders(confounders):
    """Split confounder columns into fully observed L_O and partially missing L_M.

    A column belongs to L_M if ANY entry is missing (including a column that is
    entirely missing). Rows and column order are preserved; nothing is imputed
    or dropped. Missingness uses pandas.isna (NaN, None, pd.NA, NaT); by
    default infinity is not classified as missing. This does not encode categorical variables.

    Example:
        L_O, L_M = split_confounders(data[['age', 'income', 'education']])

    Keyword arguments:
    confounders -- the confounders only, excluding A and Y: a DataFrame, a 2D
        array-like with one column per confounder, or a 1D array-like for a
        single confounder.

    Returns:
    L_O -- the columns with no missing entries.
    L_M -- the columns with at least one missing entry.
        Both are DataFrames (keeping column names and index) for DataFrame
        input, and 2D NumPy arrays otherwise. A group with no columns has
        shape (n, 0).
    """
    if isinstance(confounders, pd.DataFrame):
        partially_missing = confounders.isna().any(axis=0).to_numpy()
        L_O = confounders.loc[:, ~partially_missing].copy()
        L_M = confounders.loc[:, partially_missing].copy()
    else:
        confounders = np.asarray(confounders)
        if confounders.ndim == 1:
            confounders = confounders[:, None]
        if confounders.ndim != 2:
            raise ValueError('confounders must be a table or a 1D/2D array.')
        partially_missing = pd.isna(confounders).any(axis=0)
        L_O = confounders[:, ~partially_missing].copy()
        L_M = confounders[:, partially_missing].copy()
    return L_O, L_M
