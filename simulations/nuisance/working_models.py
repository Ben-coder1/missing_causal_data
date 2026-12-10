"""Parametric nuisance-model specifications from Web Appendix M.

The package fits models on the columns it is given, without interactions,
so each specification is a model object that builds its own design matrix
from the package's column layout:

    outcome:                    [1, exposure, observed_confounders, missing_confounders...]
                                -> regression object
    backward:                   [1, observed_confounders, missing_confounders[:k-1]]
                                -> regression object
    exposure, exposure_observed: [observed_confounders, missing_confounders...]
                                -> classifier object
    confounder_observed (stage k): [observed_confounders, missing_confounders[:k-1]]
                                -> classifier object

Specifications (the specs_name argument):
    'correct'                 outcome = data-generating model; probability models
                              saturated ("cannot be misspecified").
    'misspecified_outcome'    logit T1 = k0 + k1 exposure + k2 observed_confounders + k3 L_M1 L_M2.
    'misspecified_exposure'   logit exposure_probability = a0 + a1 observed_confounders + a2 L_M2;
    in Scenario II
                              also logit exposure_observed_probability = b0 + b1 L_O + b2 L_M2, as
                              in the authors' MNAR2_simulation_study/misspecify scripts.
Backward regressions are always saturated in their (binary) predictors.
ICE, IPW, CC and MI reuse the same objects so all methods share one spec.
"""

import itertools

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin

from config import MANY_COVARIATES_OUTCOME_RIDGE
from .fast_logistic import logistic_mle

PAPER_SPECS = ('correct', 'misspecified_outcome', 'misspecified_exposure')
FAMILY_SPECS = ('main_effects', 'true_outcome')



# ---------------------------------------------------------------- designs
class Columns:
    """A design function: keep some columns and append products of column pairs.

    Keyword arguments:
    keep -- column positions of X to keep, in this order.
    products -- (i, j) position pairs; each adds the column X[:, i] * X[:, j]
        (default ()).

    Calling it on (m, d) X returns (m, len(keep) + len(products)).
    """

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
    Calling it on (m, d) X returns every product of 1, 2, ..., all the
    non-intercept columns (2^d' - 1 columns for d' of them), after the
    intercept column if any; with no columns to interact, an (m, 1) column
    of ones. NaN entries are allowed (they are not checked); a finite
    non-binary entry raises ValueError.

    Keyword arguments:
    intercept_col -- position of a column of ones to keep once, first, and
        not interact (default None: no intercept column; the classifier
        adds its own).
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
    """Logistic regression on [1, design(X)]; sklearn-compatible.

    Unpenalized apart from logistic_mle's 1e-8 ridge, which only keeps
    separated fits finite.

    An intercept is always added, so design(X) must not include one. Fitting
    needs exactly two classes in y (else ValueError); predict_proba columns
    follow classes_ (sorted).

    Keyword arguments:
    design -- a function (m, d) X -> (m, d') design, such as Columns,
        Saturated or Terms (default None: X as it is, main effects).
    """

    def __init__(self, design=None):
        self.design = design

    def _design_matrix(self, X):
        """[1, design(X)] as a float array."""
        X = np.asarray(X, dtype=float)
        design_matrix = X if self.design is None else self.design(X)
        return np.column_stack((np.ones(len(X)), design_matrix))

    def fit(self, X, y):
        """Fit on (m, d) X and (m,) binary y (any two labels); returns self."""
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError('DesignLogisticClassifier needs two classes.')
        self.coef_, _ = logistic_mle(self._design_matrix(X), y == self.classes_[1])
        return self

    def predict_proba(self, X):
        """(m, 2) probabilities of classes_[0] and classes_[1]."""
        p = expit(self._design_matrix(X) @ self.coef_)
        return np.column_stack((1 - p, p))


class DesignGLMRegressor:
    """Binomial GLM (logit link) for binary or fractional responses.

    X arrives with the package's intercept column; design(X) must return the
    full design including an intercept. predict returns means. ridge adds
    an L2 penalty (ridge / 2) |beta|^2 on every coefficient but the
    intercept (column 0), which keeps fits finite under separation.

    Keyword arguments:
    design -- a function of the package's X (intercept in column 0) that
        returns the full design, intercept first (default None: X as it is).
    ridge -- L2 penalty on the non-intercept coefficients; 0 for none, but
        a 1e-8 ridge is always applied by logistic_mle (default 0.).
    """

    def __init__(self, design=None, ridge=0.):
        self.design = design
        self.ridge = ridge

    def _design_matrix(self, X):
        """design(X) as a float array."""
        X = np.asarray(X, dtype=float)
        return X if self.design is None else self.design(X)

    def fit(self, X, y):
        """Fit on (m, d) X and (m,) y in [0, 1] (binary or fractional); returns self."""
        design_matrix = self._design_matrix(X)
        if self.ridge:
            penalty = np.full(design_matrix.shape[1], float(self.ridge))
            penalty[0] = 1e-8
            self.coef_, _ = logistic_mle(design_matrix, y, ridge=penalty)
        else:
            self.coef_, _ = logistic_mle(design_matrix, y)
        return self

    def predict(self, X):
        """(m,) fitted means in (0, 1)."""
        return expit(self._design_matrix(X) @ self.coef_)


# ------------------------------------------------------- working models
def choose_models(specs_name, meta, learner='spec', method=None, learner_params=None):
    """Every working model one method fits, for one scenario, spec and learner.

    The spec gives the outcome, backward and probability models: the D1-D4 models
    for a D1-D4 family or a ten-covariate scenario, the paper's models for
    everything else. A learner other than 'spec' then replaces the three
    probability models (exposure, exposure_observed, confounder_observed);
    only TMLE and CVTMLE take a learner, so with another method it must be
    'spec', and method is required whenever learner is not 'spec'.

    Keyword arguments:
    specs_name -- the spec: one of PAPER_SPECS for the paper's scenarios,
        one of FAMILY_SPECS for D1-D4 and the ten-covariate scenarios (meta
        with 'family' or 'many_covariates'). Others raise ValueError.
    meta -- the scenario's meta (data.meta or Scenario.meta).
    learner -- 'spec', a built-in name ('logistic_main', 'spline',
        'spline_int2', 'spline_int3'), any classifier object with fit and
        predict_proba, or a (name, model) pair (default 'spec').
    method -- the method name, needed when learner is not 'spec'; it must
        then be TMLE or CVTMLE (optionally suffixed), else ValueError
        (default None).
    learner_params -- {built-in learner name: settings overriding its
        defaults}, e.g. {'spline': {'n_knots': 8}}; only the entry for
        this learner is used (default None).

    Returns:
    dict with keys outcome, backward, exposure, exposure_observed, confounder_observed, plus
    probability_bound for ML learners. Objects are unfitted templates; the
    package and the methods copy them per fit.
    """
    from .learners import apply_learner, learner_name, uses_pi   # learners imports this module
    family = 'family' in meta or 'many_covariates' in meta
    models = (
        build_family_models(specs_name, meta) if family else build_paper_models(specs_name, meta)
    )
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

    Not general: they are written for one observed_confounders column and the two confounders
    L_M1 and L_M2, whose positions come from meta['lm1_col'] and
    meta['lm2_col'], and for binary covariates (Saturated refuses others).

    Keyword arguments:
    specs_name -- one of PAPER_SPECS; others raise ValueError.
    meta -- the scenario's meta: needs 'lm1_col' and 'lm2_col'; 'scenario'
        == 'II' also misspecifies exposure_observed_probability under 'misspecified_exposure'.

    Returns:
    dict with keys outcome, backward, exposure, exposure_observed, confounder_observed (unfitted).
    """
    if specs_name not in PAPER_SPECS:
        raise ValueError(f'Unknown spec {specs_name!r}; choose from {PAPER_SPECS}.')
    missing_confounder_1_position, missing_confounder_2_position = meta['lm1_col'], meta['lm2_col']
    # Outcome model columns: 0 intercept, 1 exposure, 2 observed_confounders,
    # 3 + j for missing_confounders column j.
    missing_confounder_1_column, missing_confounder_2_column, observed_confounder_column = (
        3 + missing_confounder_1_position,
        3 + missing_confounder_2_position,
        2,
    )
    if specs_name == 'misspecified_outcome':
        outcome = Columns([0, 1, observed_confounder_column],
                          products=[(missing_confounder_1_column, missing_confounder_2_column)])
    else:
        outcome = Columns([0, 1, 2, 3, 4],
                          products=[(missing_confounder_1_column, missing_confounder_2_column),
                                    (missing_confounder_1_column, observed_confounder_column)])
    if specs_name == 'misspecified_exposure':
        # Exposure model columns: 0 observed_confounders, 1 + j for missing_confounders column j.
        exposure = Columns([0, 1 + missing_confounder_2_position])
    else:
        exposure = Saturated()
    if specs_name == 'misspecified_exposure' and meta.get('scenario') == 'II':
        # Exposure-observed model columns: 0 observed_confounders, 1 + j for
        # missing_confounders column j (RA ~ LO + LM2).
        exposure_observed = Columns([0, 1 + missing_confounder_2_position])
    else:
        exposure_observed = Saturated()
    return {
        'outcome': DesignGLMRegressor(outcome),
        'backward': DesignGLMRegressor(Saturated(intercept_col=0)),
        'exposure': DesignLogisticClassifier(exposure),
        'exposure_observed': DesignLogisticClassifier(exposure_observed),
        'confounder_observed': DesignLogisticClassifier(Saturated()),
    }



# ------------------------------------------------------ D1-D4 families
class Terms:
    """Design from named terms: `names` labels the columns of the package's
    X for this stage, and terms(c) returns a list of arrays built from c[name].
    The intercept column (if any) is kept first.

    Keyword arguments:
    names -- one name per column of the X this design receives, in order,
        e.g. ['1', 'A', 'L_O', 'L_M2', 'L_M1'] for the outcome model.
    terms -- function {name: (m,) column} -> list of (m,) arrays (booleans
        allowed, converted to float).
    intercept_col -- position of the intercept column in X, kept first
        (default None).
    """

    def __init__(self, names, terms, intercept_col=None):
        self.names, self.terms, self.intercept_col = list(names), terms, intercept_col

    def __call__(self, X):
        covariates = {name: X[:, j] for j, name in enumerate(self.names)}
        parts = [] if self.intercept_col is None else [X[:, self.intercept_col]]
        parts += [np.asarray(t, dtype=float) for t in self.terms(covariates)]
        return np.column_stack(parts)


def true_outcome_terms(nonlinear):
    """The generating outcome terms of dgp/families.py, as a Terms function.

    Keyword arguments:
    nonlinear -- True for the D3/D4 outcome, False for D1/D2.

    Returns:
    function {name: column} -> list of (m,) arrays (no intercept).
    """
    if nonlinear:
        return lambda covariates: [covariates['A'], covariates['L_M1'], covariates['L_M1'] ** 2,
                                   covariates['L_M2'], covariates['L_O'],
                                   (covariates['L_M1'] > 0) * covariates['L_M2'],
                                   covariates['A'] * covariates['L_M1']]
    return lambda covariates: [covariates['A'], covariates['L_O'], covariates['L_M1'],
                               covariates['L_M2'], covariates['L_M1'] * covariates['L_O']]


def many_covariates_outcome_terms(shape):
    """The generating outcome terms of dgp/many_covariates.py, as a Terms function.

    Keyword arguments:
    shape -- the scenario's shape (meta['many_covariates']); any shape not
        named below gets the linear terms.

    Returns:
    function {name: column} -> list of (m,) arrays: exposure, exposure L_M1, then the
    shape's terms (no intercept).
    """
    def terms(covariates):
        if shape == 'additive':
            parts = [np.sin(1.5 * covariates['L_M1']), np.cos(1.5 * covariates['L_M2']),
                     covariates['L_M3'] > 0,
                     np.minimum(np.abs(covariates['L_M4']), 2), covariates['L_M5'] > .5,
                     covariates['L_O'], covariates['L_M6'], covariates['L_M7'], covariates['L_M8'],
                     covariates['L_M9']]
        elif shape == 'riskscore':
            index = (
                covariates['L_M1']
                + covariates['L_M2']
                - covariates['L_M3']
                + covariates['L_M4']
                - covariates['L_M5']
                + covariates['L_O']
            )
            parts = [np.sin(.6 * index), covariates['L_M6'], covariates['L_M7'], covariates['L_M8'],
                     covariates['L_M9']]
        elif shape == 'smooth':
            parts = [np.sin(covariates['L_M1'] + covariates['L_M2']),
                     np.tanh(covariates['L_M3'] * covariates['L_M4']),
                     np.sin(covariates['L_M1']) * np.cos(covariates['L_M5']) * (2 * covariates['L_M6'] - 1),
                     np.cos(covariates['L_M2'] - covariates['L_M3']) * covariates['L_O'],
                     covariates['L_O'], covariates['L_M6'], covariates['L_M7'], covariates['L_M8'],
                     covariates['L_M9']]
        else:
            parts = [covariates[name] for name in covariates if name.startswith('L_')]
        if shape == 'interactions':
            parts += [covariates['L_M1'] * covariates['L_M2'],
                      covariates['L_M3'] * covariates['L_M6'],
                      covariates['L_O'] * covariates['L_M7'],
                      covariates['L_M4'] * covariates['L_M5'],
                      covariates['L_M1'] * covariates['L_M4'] * covariates['L_M8']]
        return [covariates['A'], covariates['A'] * covariates['L_M1']] + parts
    return terms


def build_family_models(specs_name, meta):
    """Models for the D1-D4 families (dgp/families.py) and the
    ten-covariate scenarios (dgp/many_covariates.py).

    main_effects   what a practitioner would fit: every GLM on main effects
                   (outcome on [1, exposure, observed_confounders, missing_confounders];
                   exposure_probability, exposure_observed_probability and
                   confounder_observed_probability on their inputs).
    true_outcome   as main_effects, but the outcome uses the generating terms,
                   which is exactly correct in every structure (each R is
                   independent of outcome given exposure and confounders).
    Backward regressions have binary inputs only (L_O, and L_M2 first in
    TMLE-B), so they are saturated, i.e. exact. The family studies compare TMLE's pi
    learners (logistic_main vs spline) on top of these. The ten-covariate
    scenarios' outcome model has an L2 ridge, config.MANY_COVARIATES_OUTCOME_RIDGE.

    Keyword arguments:
    specs_name -- 'main_effects' or 'true_outcome'; others raise ValueError.
    meta -- the scenario's meta: 'observed_confounder_names' and 'missing_confounder_names' (for
        true_outcome's column names), and 'nonlinear_outcome' (families) or
        'many_covariates' (the shape).

    Returns:
    dict with keys outcome, backward, exposure, exposure_observed, confounder_observed (unfitted).
    """
    if specs_name not in FAMILY_SPECS:
        raise ValueError(f'Unknown spec {specs_name!r} for a D1-D4 family; choose from {FAMILY_SPECS}.')
    outcome = None
    if specs_name == 'true_outcome':
        names = (['1', 'A'] + list(meta['observed_confounder_names'])
                 + list(meta['missing_confounder_names']))
        terms = (many_covariates_outcome_terms(meta['many_covariates']) if 'many_covariates' in meta
                 else true_outcome_terms(meta['nonlinear_outcome']))
        outcome = Terms(names, terms, intercept_col=0)
    ridge = MANY_COVARIATES_OUTCOME_RIDGE if 'many_covariates' in meta else 0.
    return {
        'outcome': DesignGLMRegressor(outcome, ridge=ridge),
        'backward': DesignGLMRegressor(Saturated(intercept_col=0)),
        'exposure': DesignLogisticClassifier(None),
        'exposure_observed': DesignLogisticClassifier(None),
        'confounder_observed': DesignLogisticClassifier(None),
    }
