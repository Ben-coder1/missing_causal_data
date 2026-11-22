"""Regression choices matching the authors' MNAR2 simulation formulas.

All feature transformations live in these estimators; L and TMLEA are unchanged.
Statsmodels GLMs use the same unpenalized binomial score equations as R.
"""

import numpy as np
import statsmodels.api as sm


def probability_design(X, kind):
    if kind == 'RL':
        return np.column_stack((np.ones(len(X)), X))
    lo, lm1, lm2 = X.T
    if kind == 'misspecified':
        return np.column_stack((np.ones(len(X)), lo, lm2))
    if kind == 'A':
        return np.column_stack((np.ones(len(X)), lo, lm1, lm2, lo * lm1))
    if kind == 'RA':
        return np.column_stack((np.ones(len(X)), lo, lm1, lm2,
                                lo * lm1, lo * lm2, lm1 * lm2, lo * lm1 * lm2))
    raise ValueError(kind)


class PaperProbabilityRegression:
    def __init__(self, kind):
        self.kind = kind

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.model = sm.GLM(y.astype(float), probability_design(X, self.kind),
                            family=sm.families.Binomial()).fit()
        return self

    def predict_proba(self, X):
        p = self.model.predict(probability_design(X, self.kind))
        return np.column_stack((1 - p, p))


def outcome_design(X, misspecified):
    intercept, a, lo, lm1, lm2 = X.T
    if misspecified:
        return np.column_stack((intercept, a, lo, lm1 * lm2))
    return np.column_stack((intercept, a, lo, lm1, lm2, lm1 * lm2, lm1 * lo))


class PaperOutcomeRegression:
    def __init__(self, X, Y, misspecified=False):
        self.misspecified = misspecified
        self.model = sm.GLM(Y, outcome_design(X, misspecified),
                            family=sm.families.Binomial()).fit()

    def predict(self, X):
        return self.model.predict(outcome_design(X, self.misspecified))


def fit_paper_outcome(X, Y):
    return PaperOutcomeRegression(X, Y)


def fit_misspecified_outcome(X, Y):
    return PaperOutcomeRegression(X, Y, misspecified=True)
