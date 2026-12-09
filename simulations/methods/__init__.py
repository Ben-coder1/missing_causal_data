"""Method registry.

Each method is f(data, models, a=1, rng=None) -> dict with 'estimate' (and
optionally 'if_se'). A bare name ('ICE') uses the variant matching the
scenario's identifying assumption; a suffixed name ('ICE-A', 'TMLE-B')
forces that variant. Add a method by adding it to
METHODS.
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
    base, _, variant = name.partition('-')
    if base not in METHODS:
        raise ValueError(f'Unknown method {name!r}; choose from {list(METHODS)}.')
    if variant and variant not in ('A', 'B'):
        raise ValueError(f'Unknown variant in {name!r}.')
    return base, variant or None


def label(name, identification):
    """Table label: CC, MI, or method-variant as in the paper."""
    base, variant = parse(name)
    if base in ('CC', 'MI'):
        return base
    return f'{base}-{variant or SUFFIX[identification]}'


def run_method(name, data, models, a=1, rng=None):
    base, variant = parse(name)
    if variant is not None:
        data = replace(data, meta=dict(data.meta, identification=variant))
    return METHODS[base](data, models, a, rng)


__all__ = ['METHODS', 'MethodNotAvailable', 'label', 'parse', 'run_method']
