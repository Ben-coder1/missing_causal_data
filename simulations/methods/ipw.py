"""(iv) Inverse probability weighted estimators (Web Appendix G).

Each solves P_n{w (outcome - psi)} = 0, i.e. psi = sum(w outcome) / sum(w), with
    joint/A: w = I(exposure=a, complete_case=1) / {pi_A pi_RA pi_RL(observed_confounders)}  (G.2, G.4)
    B:       w = I(exposure=a, complete_case=1) / {pi_A pi_RA prod_k pi_RLk}               (G.6)
with pi_A, pi_RA and pi_RL the exposure, exposure_observed and confounder_observed models.
Probability models are fitted exactly where the package fits them.
"""

import numpy as np

from .common import fit_classifier, masks, class_probability


def ipw(data, models, target_exposure=1, rng=None):
    """IPW estimate (Hajek form): IPW-A for 'joint' and 'A', IPW-B for 'B'.

    exposure_model is fitted on complete cases, exposure_observed_model on rows with all of
    missing_confounders observed, and confounder_observed_model on everyone (A) or stage by stage on
    rows with the earlier missing_confounders columns observed (B).

    Keyword arguments: as methods.run_method; rng is unused.

    Returns:
    {'estimate': float}. Raises ValueError for an unknown identification.
    """
    ident = data.meta['identification']
    exposure_observed, observed_through_stage, complete_case = masks(data)
    observed_confounders, missing_confounders = data.observed_confounders, data.missing_confounders
    exposure, outcome = data.exposure, data.outcome
    confounders = np.column_stack((observed_confounders, missing_confounders))
    all_confounders_observed = observed_through_stage[:, -1]
    treated = complete_case & (exposure == target_exposure)
    treated_confounders = confounders[treated]

    exposure_model = fit_classifier(models['exposure'], confounders[complete_case],
                                    exposure[complete_case])
    exposure_observed_model = fit_classifier(models['exposure_observed'],
                                             confounders[all_confounders_observed],
                                             exposure_observed[all_confounders_observed])
    denominator = (class_probability(exposure_model, treated_confounders, target_exposure)
                   * class_probability(exposure_observed_model, treated_confounders, True))

    if ident in ('joint', 'A'):
        confounder_observed_model = fit_classifier(models['confounder_observed'],
                                                   observed_confounders, all_confounders_observed)
        denominator *= class_probability(confounder_observed_model,
                                         observed_confounders[treated], True)
        weights = 1 / denominator
    elif ident == 'B':
        eligible = np.ones(data.n, bool)
        for stage in range(missing_confounders.shape[1]):
            X = np.column_stack((observed_confounders, missing_confounders[:, :stage]))
            model = fit_classifier(models['confounder_observed'], X[eligible],
                                   data.each_confounder_observed[eligible, stage])
            denominator *= class_probability(model, X[treated], True)
            eligible &= data.each_confounder_observed[:, stage]
        weights = 1 / denominator
    else:
        raise ValueError(f'Unknown identification {ident!r}.')
    return {'estimate': float(np.sum(weights * outcome[treated]) / np.sum(weights))}
