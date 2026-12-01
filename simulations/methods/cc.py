"""(i) Complete case analysis followed by complete-data TMLE (Web Appendix J)."""

from .common import masks
from .tmle import complete_data_tmle


def complete_case(data, models, a=1, rng=None):
    _, _, R = masks(data)
    return {'estimate': complete_data_tmle(
        data.Y[R], data.A[R], data.L_O[R], data.L_M[R], models, a)}
