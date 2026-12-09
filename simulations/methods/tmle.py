"""Thin wrappers around the package's TMLEA / TMLEB, their cross-fitted
versions CVTMLEA / CVTMLEB, and their EIF-based SE.

Scenario I (joint) and I_A use TMLE-A; I_B uses TMLE-B.
"""

from _package import CVTMLEA, CVTMLEB, TMLEA, TMLEB
from config import CV_FOLDS
from .common import MethodNotAvailable


def _estimators(models):
    """The package's estimators dict: pi_A, pi_RA, pi_RL, eta_1 (outcome) and eta_0 (backward)."""
    return dict({k: models[k] for k in ('pi_A', 'pi_RA', 'pi_RL')},
                eta_1=models['outcome'], eta_0=models['backward'])


def _bound(models):
    """models['probability_bound'] (set by apply_learner for ML learners), else None."""
    return models.get('probability_bound')


def complete_data_tmle(Y, A, L_O, L_M, models, a=1):
    """Complete-data TMLE (used by CC and MI): TMLEA with nothing missing.

    Keyword arguments:
    Y -- (m,) outcome.
    A -- (m,) exposure, no NaN.
    L_O -- (m, p) always-observed confounders.
    L_M -- (m, q) confounders, no NaN (complete cases or imputed).
    models -- working models (uses outcome, backward, pi_A, probability_bound).
    a -- exposure level (default 1).

    Returns:
    float, the estimate of E(Y^a).
    """
    return float(TMLEA(Y, A, L_O, L_M, a,
                       estimators={'pi_A': models['pi_A'], 'eta_1': models['outcome'],
                                   'eta_0': models['backward']},
                       probability_bound=_bound(models))[0])


def tmle(data, models, a=1, rng=None):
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
    out = fit(data.Y, data.A, data.L_O, data.L_M, a, estimators=_estimators(models),
              probability_bound=_bound(models), return_inference=True)
    # if_se is the package's influence-function SE (influence_functions.py).
    return {'estimate': float(out['estimates'][0]), 'if_se': float(out['se'][0])}


def cv_tmle(data, models, a=1, rng=None):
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
    out = fit(data.Y, data.A, data.L_O, data.L_M, a, folds=CV_FOLDS,
              random_state=seed, estimators=_estimators(models),
              probability_bound=_bound(models), return_inference=True)
    return {'estimate': float(out['estimates'][0]), 'if_se': float(out['se'][0])}
