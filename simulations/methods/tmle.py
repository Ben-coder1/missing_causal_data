"""Thin wrapper around the package's TMLEA / TMLEB and their EIF-based SE.

Scenario I (joint) and I_A use TMLE-A; I_B uses TMLE-B.
"""

import numpy as np

from _package import LOGISTIC_LINK_FUNCTION_SUITE, TMLEA, TMLEB
from .common import MethodNotAvailable


def _suite(models):
    suite = LOGISTIC_LINK_FUNCTION_SUITE.copy()
    suite['estimate_eta_1'] = models['outcome']
    suite['estimate_eta_0'] = models['backward']
    return suite


def _estimators(models):
    return {k: models[k] for k in ('pi_A', 'pi_RA', 'pi_RL')}


def complete_data_tmle(Y, A, L_O, L_M, models, a=1):
    """Complete-data TMLE (used by CC and MI): TMLEA with nothing missing."""
    return float(TMLEA(Y, A, L_O, L_M, np.array([a]),
                       estimators={'pi_A': models['pi_A']},
                       link_function_suite=_suite(models))[0])


def tmle(data, models, a=1, rng=None):
    ident = data.meta['identification']
    if ident not in ('joint', 'A', 'B'):
        raise MethodNotAvailable(f'No TMLE variant for identification {ident!r}.')
    fit = TMLEA if ident in ('joint', 'A') else TMLEB
    out = fit(data.Y, data.A, data.L_O, data.L_M, np.array([a]),
              estimators=_estimators(models), link_function_suite=_suite(models),
              return_inference=True)
    # if_se is the package's influence-function SE (influence_functions.py).
    return {'estimate': float(out['estimates'][0]), 'if_se': float(out['se'][0])}
