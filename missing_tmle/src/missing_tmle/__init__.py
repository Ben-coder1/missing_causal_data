"""TMLE-A and TMLE-B for causal effects with a missing exposure and missing confounders.

Main entry points:
    TMLEA, TMLEB        TMLE-A (Algorithm 1) and TMLE-B (Algorithm 2)
    CVTMLEA, CVTMLEB    their cross-fitted (CV-TMLE) versions
    contrast            differences of estimates, from return_inference=True
    split_confounders   split confounders into observed_confounders and missing_confounders
    FractionalClassifierRegressor
                        a scikit-learn classifier as a regression for responses in [0, 1]

Example:
    from missing_tmle import TMLEA
    estimates = TMLEA(outcome, exposure, observed_confounders, missing_confounders,
                      target_exposures=[0, 1])
"""

from .tmle_a import TMLEA
from .tmle_b import TMLEB
from .cv_tmle_a import CVTMLEA
from .cv_tmle_b import CVTMLEB
from .influence_functions import contrast, wald_inference
from .data_preparation import split_confounders
from .link_function_suites import LOGISTIC_LINK_FUNCTION_SUITE
from .model_dictionaries import AlwaysObserved
from .fractional import FractionalClassifierRegressor

__all__ = [
    'TMLEA', 'TMLEB', 'CVTMLEA', 'CVTMLEB', 'contrast', 'wald_inference',
    'split_confounders', 'LOGISTIC_LINK_FUNCTION_SUITE', 'AlwaysObserved',
    'FractionalClassifierRegressor',
]
