"""Parametric nuisance-model specifications from Web Appendix M.

The package fits models on the columns it is given, without interactions,
so each specification is a model object that builds its own design matrix
from the package's column layout:

    outcome (eta_1):      [1, A, L_O, L_M...]        -> regression object
    backward (eta_0 ...): [1, L_O, L_M[:k-1]]        -> regression object
    pi_A, pi_RA:          [L_O, L_M...]              -> classifier object
    pi_RL (stage k):      [L_O, L_M[:k-1]]           -> classifier object

Specifications (the specs_name argument):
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

PAPER_SPECS = ('correct', 'misspecified_outcome', 'misspecified_exposure')
FAMILY_SPECS = ('main_effects', 'true_outcome')
# L2 penalty on the outcome GLM in the ten-covariate studies (dgp/many_covariates.py):
# at n = 100 the unpenalized fit separates and predicts exactly 0 or 1.
MANY_COVARIATES_OUTCOME_RIDGE = 1.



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
        finite = X[:, columns][np.isfinite(X[:, columns])]
        if not np.isin(finite, (0., 1.)).all():
            raise ValueError('Saturated needs binary columns; got a non-binary one '
                             '(a continuous covariate cannot be saturated).')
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
    full design including an intercept. predict returns means. ridge adds
    an L2 penalty (ridge / 2) |beta|^2 on every coefficient but the
    intercept (column 0), which keeps fits finite under separation.
    """

    def __init__(self, design=None, ridge=0.):
        self.design = design
        self.ridge = ridge

    def _X(self, X):
        X = np.asarray(X, dtype=float)
        return X if self.design is None else self.design(X)

    def fit(self, X, y):
        Z = self._X(X)
        if self.ridge:
            penalty = np.full(Z.shape[1], float(self.ridge))
            penalty[0] = 1e-8
            self.coef_, _ = logistic_mle(Z, y, ridge=penalty)
        else:
            self.coef_, _ = logistic_mle(Z, y)
        return self

    def predict(self, X):
        return expit(self._X(X) @ self.coef_)


# ------------------------------------------------------- working models
def choose_models(specs_name, meta, learner='spec', method=None, learner_params=None):
    """Every working model one method fits, for one scenario, spec and learner.

    The spec gives the outcome, backward and pi models: the D1-D4 models
    for a D1-D4 family, the paper's models for everything else. A learner
    other than 'spec' then replaces the three pi models (pi_A, pi_RA,
    pi_RL); only TMLE takes a learner, so with another method it must be
    'spec', and method is required whenever learner is not 'spec'.

    learner is 'spec', a built-in name ('logistic_main',
    'spline'), any classifier object with fit and predict_proba, or a
    (name, model) pair. learner_params maps a built-in learner's name to
    settings overriding its defaults, e.g. {'spline': {'n_knots': 8}}.

    Returns a dict with keys outcome, backward, pi_A, pi_RA, pi_RL. Objects
    are unfitted templates; the package and the methods copy them per fit.
    """
    from .learners import apply_learner, learner_name, uses_pi   # learners imports this module
    family = 'family' in meta or 'many_covariates' in meta
    models = build_family_models(specs_name, meta) if family else build_paper_models(specs_name, meta)
    name = learner_name(learner)
    if name == 'spec':
        return models
    if method is None:
        raise ValueError('Pass method when choosing a learner: only TMLE takes one.')
    if not uses_pi(method):
        raise ValueError(f'Only TMLE takes a learner; {method} uses the spec\'s models.')
    return apply_learner(models, learner, params=(learner_params or {}).get(name))


def build_paper_models(specs_name, meta):
    """The paper's working models (Scenarios I, II, III only).

    Not general: they are written for one L_O column and the two confounders
    L_M1 and L_M2, whose positions come from meta['lm1_col'] and
    meta['lm2_col']. specs_name is one of PAPER_SPECS.
    """
    if specs_name not in PAPER_SPECS:
        raise ValueError(f'Unknown spec {specs_name!r}; choose from {PAPER_SPECS}.')
    lm1, lm2 = meta['lm1_col'], meta['lm2_col']
    # eta_1 columns: 0 intercept, 1 A, 2 L_O, 3 + j for L_M column j.
    o_lm1, o_lm2, o_lo = 3 + lm1, 3 + lm2, 2
    if specs_name == 'misspecified_outcome':
        outcome = Columns([0, 1, o_lo], products=[(o_lm1, o_lm2)])
    else:
        outcome = Columns([0, 1, 2, 3, 4], products=[(o_lm1, o_lm2), (o_lm1, o_lo)])
    if specs_name == 'misspecified_exposure':
        # pi_A columns: 0 L_O, 1 + j for L_M column j.
        exposure = Columns([0, 1 + lm2])
    else:
        exposure = Saturated()
    if specs_name == 'misspecified_exposure' and meta.get('scenario') == 'II':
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



# ------------------------------------------------------ D1-D4 families
class Terms:
    """Design from named terms: `names` labels the columns of the package's
    X for this stage, and terms(c) returns a list of arrays built from c[name].
    The intercept column (if any) is kept first."""

    def __init__(self, names, terms, intercept_col=None):
        self.names, self.terms, self.intercept_col = list(names), terms, intercept_col

    def __call__(self, X):
        c = {name: X[:, j] for j, name in enumerate(self.names)}
        parts = [] if self.intercept_col is None else [X[:, self.intercept_col]]
        parts += [np.asarray(t, dtype=float) for t in self.terms(c)]
        return np.column_stack(parts)


def true_outcome_terms(nonlinear):
    """The generating outcome terms of dgp/families.py."""
    if nonlinear:
        return lambda c: [c['A'], c['L_M1'], c['L_M1'] ** 2, c['L_M2'], c['L_O'],
                          (c['L_M1'] > 0) * c['L_M2'], c['A'] * c['L_M1']]
    return lambda c: [c['A'], c['L_O'], c['L_M1'], c['L_M2'], c['L_M1'] * c['L_O']]


def many_covariates_outcome_terms(shape):
    """The generating outcome terms of dgp/many_covariates.py."""
    def terms(c):
        if shape == 'additive':
            parts = [np.sin(1.5 * c['L_M1']), np.cos(1.5 * c['L_M2']), c['L_M3'] > 0,
                     np.minimum(np.abs(c['L_M4']), 2), c['L_M5'] > .5,
                     c['L_O'], c['L_M6'], c['L_M7'], c['L_M8'], c['L_M9']]
        elif shape == 'riskscore':
            index = (c['L_M1'] + c['L_M2'] - c['L_M3'] + c['L_M4'] - c['L_M5'] + c['L_O'])
            parts = [np.sin(.6 * index), c['L_M6'], c['L_M7'], c['L_M8'], c['L_M9']]
        elif shape == 'smooth':
            parts = [np.sin(c['L_M1'] + c['L_M2']), np.tanh(c['L_M3'] * c['L_M4']),
                     np.sin(c['L_M1']) * np.cos(c['L_M5']) * (2 * c['L_M6'] - 1),
                     np.cos(c['L_M2'] - c['L_M3']) * c['L_O'],
                     c['L_O'], c['L_M6'], c['L_M7'], c['L_M8'], c['L_M9']]
        else:
            parts = [c[name] for name in c if name.startswith('L_')]
        if shape == 'interactions':
            parts += [c['L_M1'] * c['L_M2'], c['L_M3'] * c['L_M6'], c['L_O'] * c['L_M7'],
                      c['L_M4'] * c['L_M5'], c['L_M1'] * c['L_M4'] * c['L_M8']]
        return [c['A'], c['A'] * c['L_M1']] + parts
    return terms


def build_family_models(specs_name, meta):
    """Models for the D1-D4 families (dgp/families.py) and the
    ten-covariate scenarios (dgp/many_covariates.py).

    main_effects   what a practitioner would fit: every GLM on main effects
                   (outcome on [1, A, L_O, L_M]; pi_A, pi_RA and pi_RL on
                   their inputs).
    true_outcome   as main_effects, but the outcome uses the generating terms,
                   which is exactly correct in every structure (each R is
                   independent of Y given A and L).
    Backward regressions have binary inputs only (L_O, and L_M2 first in
    TMLE-B), so they are saturated, i.e. exact. The family studies compare TMLE's pi
    learners (logistic_main vs spline) on top of these.
    """
    if specs_name not in FAMILY_SPECS:
        raise ValueError(f'Unknown spec {specs_name!r} for a D1-D4 family; choose from {FAMILY_SPECS}.')
    outcome = None
    if specs_name == 'true_outcome':
        names = ['1', 'A'] + list(meta['L_O_names']) + list(meta['L_M_names'])
        terms = (many_covariates_outcome_terms(meta['many_covariates']) if 'many_covariates' in meta
                 else true_outcome_terms(meta['nonlinear_outcome']))
        outcome = Terms(names, terms, intercept_col=0)
    ridge = MANY_COVARIATES_OUTCOME_RIDGE if 'many_covariates' in meta else 0.
    return {
        'outcome': DesignGLMRegressor(outcome, ridge=ridge),
        'backward': DesignGLMRegressor(Saturated(intercept_col=0)),
        'pi_A': DesignLogisticClassifier(None),
        'pi_RA': DesignLogisticClassifier(None),
        'pi_RL': DesignLogisticClassifier(None),
    }
