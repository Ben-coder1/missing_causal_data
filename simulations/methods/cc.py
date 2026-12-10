"""(i) Complete case analysis followed by complete-data TMLE (Web Appendix J)."""

from .common import masks
from .tmle import complete_data_tmle


def complete_case(data, models, target_exposure=1, rng=None):
    """Complete-data TMLE on the rows with exposure and all of missing_confounders observed.

    Keyword arguments: as methods.run_method; rng is unused.

    Returns:
    {'estimate': float}.
    """
    _, _, complete_case_rows = masks(data)
    return {'estimate': complete_data_tmle(
        data.outcome[complete_case_rows], data.exposure[complete_case_rows],
        data.observed_confounders[complete_case_rows], data.missing_confounders[complete_case_rows],
        models, target_exposure)}
