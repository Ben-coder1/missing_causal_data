"""Load TMLEA, TMLEB, CVTMLEA and CVTMLEB from the missing_tmle package.

Works whether or not missing_tmle is installed: python_package/src is put
first on the import path, so the repository's copy is always the one used.
"""

import os
import sys
from pathlib import Path

for _variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_variable, '1')

PACKAGE_SRC = Path(__file__).resolve().parents[1] / 'python_package' / 'src'
if str(PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(PACKAGE_SRC))

from missing_tmle import (  # noqa: E402
    CVTMLEA, CVTMLEB, LOGISTIC_LINK_FUNCTION_SUITE, TMLEA, TMLEB, AlwaysObserved,
)

__all__ = ['TMLEA', 'TMLEB', 'CVTMLEA', 'CVTMLEB', 'LOGISTIC_LINK_FUNCTION_SUITE', 'AlwaysObserved']
