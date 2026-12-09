"""(i) Complete case analysis followed by complete-data TMLE (Web Appendix J)."""

from .common import masks
from .tmle import complete_data_tmle


def complete_case(data, models, a=1, rng=None):
    """Complete-data TMLE on the rows with A and all of L_M observed.

    Keyword arguments: as methods.run_method; rng is unused.

    Returns:
    {'estimate': float}.
    """
    _, _, R = masks(data)
    return {'estimate': complete_data_tmle(
        data.Y[R], data.A[R], data.L_O[R], data.L_M[R], models, a)}
