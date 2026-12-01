"""Load TMLEA and TMLEB from python_package/src without modifying the package.

The package files use hyphenated names (TMLE-A.py), so they cannot be
imported normally; runpy loads them once per process.
"""

import os
import runpy
import sys
from pathlib import Path

for _variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_variable, '1')

PACKAGE_SRC = Path(__file__).resolve().parents[1] / 'python_package' / 'src'
if str(PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(PACKAGE_SRC))

TMLEA = runpy.run_path(str(PACKAGE_SRC / 'TMLE-A.py'))['TMLEA']
TMLEB = runpy.run_path(str(PACKAGE_SRC / 'TMLE-B.py'))['TMLEB']

from link_function_suites import LOGISTIC_LINK_FUNCTION_SUITE  # noqa: E402
from model_dictionaries import AlwaysObserved  # noqa: E402

__all__ = ['TMLEA', 'TMLEB', 'LOGISTIC_LINK_FUNCTION_SUITE', 'AlwaysObserved']
