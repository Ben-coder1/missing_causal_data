"""Method registry.

Each method is f(data, models, target_exposure=1, rng=None) -> dict with 'estimate' (and
optionally 'if_se'), where data is a dgp.ObservedData, models the dict from
nuisance.choose_models (keys outcome, backward, exposure, exposure_observed,
confounder_observed, and optionally probability_bound), target_exposure the exposure level,
and rng a numpy Generator for methods that draw random numbers (MI, CVTMLE's
folds). A bare name ('ICE') uses the variant matching the scenario's
identifying assumption; a suffixed name ('ICE-A', 'TMLE-B') forces that
variant. Add a method by adding it to METHODS.
"""

from dataclasses import replace

from .cc import complete_case
from .common import MethodNotAvailable
from .ice import ice
from .ipw import ipw
from .mi import multiple_imputation
from .tmle import cv_tmle, tmle

METHODS = {
    'CC': complete_case,
    'MI': multiple_imputation,
    'ICE': ice,
    'IPW': ipw,
    'TMLE': tmle,
    'CVTMLE': cv_tmle,
}

SUFFIX = {'joint': 'A', 'A': 'A', 'B': 'B'}


def parse(name):
    """Split a method name into (base, variant).

    Keyword arguments:
    name -- a key of METHODS, optionally with '-A' or '-B' ('TMLE-B').

    Returns:
    (base, variant): variant is 'A', 'B' or None. Unknown bases or variants
    raise ValueError.
    """
    base, _, variant = name.partition('-')
    if base not in METHODS:
        raise ValueError(f'Unknown method {name!r}; choose from {list(METHODS)}.')
    if variant and variant not in ('A', 'B'):
        raise ValueError(f'Unknown variant in {name!r}.')
    return base, variant or None


def label(name, identification):
    """Table label: CC, MI, or method-variant as in the paper.

    Keyword arguments:
    name -- method name, as for parse.
    identification -- the scenario's meta['identification']: 'joint' and
        'A' give the A variant, 'B' the B variant (used when name has no
        suffix).

    Returns:
    str, e.g. 'CC', 'TMLE-A', 'CVTMLE-B'.
    """
    base, variant = parse(name)
    if base in ('CC', 'MI'):
        return base
    return f'{base}-{variant or SUFFIX[identification]}'


def run_method(name, data, models, target_exposure=1, rng=None):
    """Run one method on one dataset.

    A suffixed name forces its variant by overriding
    data.meta['identification'] (on a copy); otherwise the scenario's
    identification picks it. CC and MI ignore the variant.

    Keyword arguments:
    name -- method name, as for parse.
    data -- dgp.ObservedData.
    models -- working models from nuisance.choose_models.
    target_exposure -- exposure level of the estimand E(Y^a) (default 1).
    rng -- numpy Generator, used by MI and CVTMLE (default None: fresh
        entropy for MI, unseeded folds for CVTMLE).

    Returns:
    dict with 'estimate' (float) and, for TMLE and CVTMLE, 'if_se'. Raises
    MethodNotAvailable when the method has no variant for the scenario.
    """
    base, variant = parse(name)
    if variant is not None:
        data = replace(data, meta=dict(data.meta, identification=variant))
    return METHODS[base](data, models, target_exposure, rng)


__all__ = ['METHODS', 'MethodNotAvailable', 'label', 'parse', 'run_method']
