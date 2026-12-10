"""Thin wrappers around the package's TMLEA / TMLEB, their cross-fitted
versions CVTMLEA / CVTMLEB, and their EIF-based SE.

Scenario I (joint) and I_A use TMLE-A; I_B uses TMLE-B.
"""

from _package import CVTMLEA, CVTMLEB, TMLEA, TMLEB
from config import CV_FOLDS
from .common import MethodNotAvailable


def _estimators(models):
    """The package's estimators dict: exposure, exposure_observed, confounder_observed, outcome and backward."""
    return dict({k: models[k] for k in ('exposure', 'exposure_observed', 'confounder_observed')},
                outcome=models['outcome'], backward=models['backward'])


def _bound(models):
    """models['probability_bound'] (set by apply_learner for ML learners), else None."""
    return models.get('probability_bound')


def complete_data_tmle(outcome, exposure, observed_confounders, missing_confounders, models,
                       target_exposure=1):
    """Complete-data TMLE (used by CC and MI): TMLEA with nothing missing.

    Keyword arguments:
    outcome -- (m,) outcome.
    exposure -- (m,) exposure, no NaN.
    observed_confounders -- (m, p) always-observed confounders.
    missing_confounders -- (m, q) confounders, no NaN (complete cases or imputed).
    models -- working models (uses outcome, backward, exposure, probability_bound).
    target_exposure -- exposure level (default 1).

    Returns:
    float, the estimate of E(Y^a).
    """
    return float(TMLEA(outcome, exposure, observed_confounders, missing_confounders,
                       target_exposure,
                       estimators={'exposure': models['exposure'], 'outcome': models['outcome'],
                                   'backward': models['backward']},
                       probability_bound=_bound(models))[0])


def tmle(data, models, target_exposure=1, rng=None):
    """TMLE-A ('joint' or 'A' identification) or TMLE-B ('B') with the package.

    Keyword arguments: as methods.run_method; rng is unused.

    Returns:
    {'estimate': float, 'if_se': float}, if_se being the package's
    influence-function SE. Raises MethodNotAvailable for another
    identification.
    """
    ident = data.meta['identification']
    if ident not in ('joint', 'A', 'B'):
        raise MethodNotAvailable(f'No TMLE variant for identification {ident!r}.')
    fit = TMLEA if ident in ('joint', 'A') else TMLEB
    out = fit(data.outcome, data.exposure, data.observed_confounders, data.missing_confounders,
              target_exposure, estimators=_estimators(models),
              probability_bound=_bound(models), return_inference=True)
    # if_se is the package's influence-function SE (influence_functions.py).
    return {'estimate': float(out['estimates'][0]), 'if_se': float(out['se'][0])}


def cv_tmle(data, models, target_exposure=1, rng=None):
    """Cross-fitted TMLE-A / TMLE-B (CV-TMLE-A/B) with config.CV_FOLDS folds.

    Keyword arguments: as methods.run_method; rng gives the fold seed
    (None: unseeded folds, so not reproducible).

    Returns:
    {'estimate': float, 'if_se': float}. Raises MethodNotAvailable for an
    identification other than 'joint', 'A' or 'B'.
    """
    ident = data.meta['identification']
    if ident not in ('joint', 'A', 'B'):
        raise MethodNotAvailable(f'No CV-TMLE variant for identification {ident!r}.')
    fit = CVTMLEA if ident in ('joint', 'A') else CVTMLEB
    seed = None if rng is None else int(rng.integers(2**31))
    out = fit(data.outcome, data.exposure, data.observed_confounders, data.missing_confounders,
              target_exposure, folds=CV_FOLDS,
              random_state=seed, estimators=_estimators(models),
              probability_bound=_bound(models), return_inference=True)
    return {'estimate': float(out['estimates'][0]), 'if_se': float(out['se'][0])}
