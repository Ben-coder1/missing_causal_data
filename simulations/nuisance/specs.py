"""Parametric nuisance-model specifications from Web Appendix M.

The package fits models on the columns it is given, without interactions,
so each specification is a model object that builds its own design matrix
from the package's column layout:

    outcome (eta_1):      [1, A, L_O, L_M...]        -> regression object
    backward (eta_0 ...): [1, L_O, L_M[:k-1]]        -> regression object
    pi_A, pi_RA:          [L_O, L_M...]              -> classifier object
    pi_RL (stage k):      [L_O, L_M[:k-1]]           -> classifier object

Specifications (spec argument):
    'correct'                 outcome = data-generating model; pi models
                              saturated ("cannot be misspecified").
    'misspecified_outcome'    logit T1 = k0 + k1 A + k2 L_O + k3 L_M1 L_M2.
    'misspecified_exposure'   logit pi_A = a0 + a1 L_O + a2 L_M2; in Scenario II
                              also logit pi_RA = b0 + b1 L_O + b2 L_M2, as in the
                              authors' MNAR2_simulation_study/misspecify scripts.
Backward regressions are always saturated in their (binary) predictors.
ICE, IPW, CC and MI reuse the same objects so all methods share one spec.
"""

import itertools

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin

from .fast_logistic import logistic_mle

SPECS = ('correct', 'misspecified_outcome', 'misspecified_exposure')


# ---------------------------------------------------------------- designs
class Columns:
    """Keep `keep` columns and append the products of column pairs."""

    def __init__(self, keep, products=()):
        self.keep = list(keep)
        self.products = list(products)

    def __call__(self, X):
        parts = [X[:, self.keep]]
        parts += [(X[:, i] * X[:, j])[:, None] for i, j in self.products]
        return np.column_stack(parts)


class Saturated:
    """All interactions of the (binary) columns; optional leading intercept.

    For binary predictors this spans every cell, so the model is saturated.
    `intercept_col` names a column of ones to keep once and not interact.
    """

    def __init__(self, intercept_col=None):
        self.intercept_col = intercept_col

    def __call__(self, X):
        columns = [j for j in range(X.shape[1]) if j != self.intercept_col]
        parts = [] if self.intercept_col is None else [X[:, [self.intercept_col]]]
        for size in range(1, len(columns) + 1):
            for combo in itertools.combinations(columns, size):
                parts.append(np.prod(X[:, list(combo)], axis=1, keepdims=True))
        if not parts:
            return np.ones((len(X), 1))
        return np.column_stack(parts)


# ----------------------------------------------------------------- models
class DesignLogisticClassifier(BaseEstimator, ClassifierMixin):
    """Unpenalized logistic regression on [1, design(X)]; sklearn-compatible."""

    def __init__(self, design=None):
        self.design = design

    def _Z(self, X):
        X = np.asarray(X, dtype=float)
        Z = X if self.design is None else self.design(X)
        return np.column_stack((np.ones(len(X)), Z))

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError('DesignLogisticClassifier needs two classes.')
        self.coef_, _ = logistic_mle(self._Z(X), y == self.classes_[1])
        return self

    def predict_proba(self, X):
        p = expit(self._Z(X) @ self.coef_)
        return np.column_stack((1 - p, p))


class DesignGLMRegressor:
    """Binomial GLM (logit link) for binary or fractional responses.

    X arrives with the package's intercept column; design(X) must return the
    full design including an intercept. predict returns means.
    """

    def __init__(self, design=None):
        self.design = design

    def _X(self, X):
        X = np.asarray(X, dtype=float)
        return X if self.design is None else self.design(X)

    def fit(self, X, y):
        self.coef_, _ = logistic_mle(self._X(X), y)
        return self

    def predict(self, X):
        return expit(self._X(X) @ self.coef_)


# ------------------------------------------------------------- builder
def build_models(spec, meta):
    """Model objects for one specification and scenario.

    Returns a dict with keys outcome, backward, pi_A, pi_RA, pi_RL. Objects
    are unfitted templates; the package and the methods copy them per fit.
    """
    if spec not in SPECS:
        raise ValueError(f'Unknown spec {spec!r}; choose from {SPECS}.')
    lm1, lm2 = meta['lm1_col'], meta['lm2_col']
    # eta_1 columns: 0 intercept, 1 A, 2 L_O, 3 + j for L_M column j.
    o_lm1, o_lm2, o_lo = 3 + lm1, 3 + lm2, 2
    if spec == 'misspecified_outcome':
        outcome = Columns([0, 1, o_lo], products=[(o_lm1, o_lm2)])
    else:
        outcome = Columns([0, 1, 2, 3, 4], products=[(o_lm1, o_lm2), (o_lm1, o_lo)])
    if spec == 'misspecified_exposure':
        # pi_A columns: 0 L_O, 1 + j for L_M column j.
        exposure = Columns([0, 1 + lm2])
    else:
        exposure = Saturated()
    if spec == 'misspecified_exposure' and meta.get('scenario') == 'II':
        # pi_RA columns: 0 L_O, 1 + j for L_M column j (RA ~ LO + LM2).
        exposure_observed = Columns([0, 1 + lm2])
    else:
        exposure_observed = Saturated()
    return {
        'outcome': DesignGLMRegressor(outcome),
        'backward': DesignGLMRegressor(Saturated(intercept_col=0)),
        'pi_A': DesignLogisticClassifier(exposure),
        'pi_RA': DesignLogisticClassifier(exposure_observed),
        'pi_RL': DesignLogisticClassifier(Saturated()),
    }
