"""Small helpers for preparing TMLE inputs."""

import numpy as np
import pandas as pd


def split_confounders(confounders):
    """Split columns into fully observed L_O and partially missing L_M.

    A column belongs to L_M if ANY entry is missing (including a column
    that is entirely missing). Rows and column order are preserved; nothing
    is imputed or dropped. Supply confounders only, excluding A and Y.

    DataFrame input returns two DataFrames, retaining column names and index.
    Array-like input returns two 2D NumPy arrays. A 1D input represents one
    confounder. If a group has no columns, its shape is (n, 0).
    Missingness uses pandas.isna (NaN, None, pd.NA, NaT); infinity is not
    classified as missing. This does not encode categorical variables.

    Example:
        L_O, L_M = split_confounders(data[['age', 'income', 'education']])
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
