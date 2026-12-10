"""Efficient influence functions (EIF) and Wald inference for TMLE-A/TMLE-B.

TMLE-A and TMLE-B are both asymptotically linear with the EIF of their identifying
formula as influence function (Wen and McGee, Theorems 1-2), so
    Var(estimate) ~= Var(D) / n,
where D is evaluated at the targeted fit. For one target a the EIF is

TMLE-A (Algorithm 1, joint all_confounders_observed):
    D = I(complete_case=1, exposure=a) /
    (exposure_probability exposure_observed_probability confounder_observed_probability) *
    (outcome - T_1*)
        + all_confounders_observed / confounder_observed_probability * (T_1* - T_0*) + T_0* - psi

TMLE-B (Algorithm 2, ordered L_M1, ..., L_Mq, cumulative C_k):
    D = I(complete_case=1, exposure=a) /
    (exposure_probability exposure_observed_probability prod_{h<=n_missing_confounders} pi_RLh) *
    (outcome - T_q*)
        + sum_{k=1}^q C_k / prod_{h<=k} pi_RLh * (targeted_current_stage* - T_{k-1}*)
        + T_0* - psi

where exposure_probability = P(exposure=a | confounders, complete_case=1),
exposure_observed_probability =
P(exposure_observed=1 | confounders, all_confounders_observed=1) and the
confounder_observed_probability terms are the confounder-observation probabilities, all as fitted by
TMLE-A or TMLE-B. Each targeting step solves one term's estimating equation, so the
empirical mean of D is zero up to the solver tolerance.

The plug-in variance is valid when the nuisance estimators are consistent
at sufficiently fast rates (for flexible learners, typically with
cross-fitting). Under misspecification of one nuisance model either estimator
stays consistent, but this variance can be off; the bootstrap is then safer.
Probabilities are used without clipping, as everywhere in the package.
"""

import numpy as np
from scipy.stats import norm

from .probability_helpers import predict_class_probability


def _treated_weight(models, confounders, treated, target_exposure,
                    confounder_observed_probability_product):
    """Compute the step 3 weight 1 /
    (exposure_probability exposure_observed_probability prod confounder_observed_probability) on
    complete cases with exposure = a.

    Keyword arguments:
    models -- fitted probability models; the exposure and exposure_observed models are
        evaluated here.
    confounders -- (n, n_observed_confounders+n_missing_confounders) all confounders
        [observed_confounders, missing_confounders].
    treated -- (n,) boolean mask of complete cases with exposure equal to target_exposure.
    target_exposure -- the target exposure value.
    confounder_observed_probability_product -- (n,) product of the confounder-observation
        probabilities, filled at least on the treated rows.

    Returns:
    weights -- (treated.sum(),) inverse-probability weights on the treated rows.
    """
    exposure_probability = predict_class_probability(models['exposure'], confounders[treated],
                                                     target_exposure)
    exposure_observed_probability = predict_class_probability(models['exposure_observed'],
                                                              confounders[treated], True)
    return 1 / (
        exposure_probability
        * exposure_observed_probability
        * confounder_observed_probability_product[treated]
    )


def influence_tmle_a(outcome, exposure, observed_confounders, missing_confounders, target_exposures,
                     models, targeted_outcome_predictions, targeted_baseline_predictions,
                     estimates):
    """Evaluate TMLE-A's efficient influence function at its targeted fit.

    See the module docstring for the formula. The inputs are TMLEA's arrays
    after validation and the fitted models and targeted predictions it
    returns with return_intermediates=True.

    Keyword arguments:
    outcome -- (n,) outcome.
    exposure -- (n,) exposure, np.nan where missing.
    observed_confounders -- (n, n_observed_confounders) fully observed confounders, two-dimensional.
    missing_confounders -- (n, n_missing_confounders) partially missing confounders,
        two-dimensional, np.nan where missing.
    target_exposures -- (n_targets,) target exposure values.
    models -- TMLEA's fitted probability models, with keys exposure, exposure_observed and
        confounder_observed.
    targeted_outcome_predictions -- (n, n_targets) targeted step 3 predictions, filled where every
        confounder is observed.
    targeted_baseline_predictions -- (n, n_targets) targeted final predictions, filled for every
        row.
    estimates -- (n_targets,) TMLE-A estimates.

    Returns:
    D -- (n, n_targets) matrix; column j is the influence function for target target_exposures[j],
        evaluated for every subject.
    """
    exposure_observed = ~np.isnan(exposure)
    all_confounders_observed = ~np.isnan(missing_confounders).any(axis=1)
    complete_case = exposure_observed & all_confounders_observed
    confounders = np.column_stack((observed_confounders, missing_confounders))
    confounder_observed_probability = np.full(len(outcome), np.nan)
    confounder_observed_probability[all_confounders_observed] = predict_class_probability(
        models['confounder_observed'], observed_confounders[all_confounders_observed], True
    )

    D = targeted_baseline_predictions - estimates[None, :]
    for target_index, target_exposure in enumerate(target_exposures):
        D[all_confounders_observed, target_index] += (
            targeted_outcome_predictions[all_confounders_observed, target_index]
            - targeted_baseline_predictions[all_confounders_observed, target_index]
        ) / confounder_observed_probability[all_confounders_observed]
        treated = complete_case & (exposure == target_exposure)
        weight = _treated_weight(models, confounders, treated, target_exposure,
                                 confounder_observed_probability)
        D[treated, target_index] += weight * (
            outcome[treated] - targeted_outcome_predictions[treated, target_index]
        )
    return D


def influence_tmle_b(outcome, exposure, observed_confounders, missing_confounders, target_exposures,
                     models, targeted_stage_predictions, estimates):
    """Evaluate TMLE-B's efficient influence function at its targeted fit.

    See the module docstring for the formula.

    Keyword arguments:
    outcome -- (n,) outcome.
    exposure -- (n,) exposure, np.nan where missing.
    observed_confounders -- (n, n_observed_confounders) fully observed confounders, two-dimensional.
    missing_confounders -- (n, n_missing_confounders) partially missing confounders in stage order,
        two-dimensional, np.nan where missing.
    target_exposures -- (n_targets,) target exposure values.
    models -- TMLEB's fitted probability models; models['confounder_observed'] is the list of
        n_missing_confounders stage models.
    targeted_stage_predictions -- TMLEB's dictionary from stage r = 0, ..., n_missing_confounders
        to the (n, n_targets) targeted predictions, filled on C_r.
    estimates -- (n_targets,) TMLE-B estimates.

    Returns:
    D -- (n, n_targets) matrix; column j is the influence function for target target_exposures[j],
        evaluated for every subject.
    """
    n_missing_confounders = missing_confounders.shape[1]
    exposure_observed = ~np.isnan(exposure)
    observed_through_stage = np.column_stack((
        np.ones(len(outcome), dtype=bool),
        np.logical_and.accumulate(~np.isnan(missing_confounders), axis=1),
    ))
    complete_case = exposure_observed & observed_through_stage[:, -1]
    confounders = np.column_stack((observed_confounders, missing_confounders))

    D = targeted_stage_predictions[0] - estimates[None, :]
    cumulative = np.ones(len(outcome))
    for stage in range(1, n_missing_confounders + 1):
        eligible = observed_through_stage[:, stage - 1]
        X = np.column_stack((observed_confounders[eligible],
                             missing_confounders[eligible, :stage - 1]))
        cumulative[eligible] *= predict_class_probability(models['confounder_observed'][stage - 1],
                                                          X, True)
        cumulative[~eligible] = np.nan
        rows = observed_through_stage[:, stage]
        D[rows] += (
            targeted_stage_predictions[stage][rows] - targeted_stage_predictions[stage - 1][rows]
        ) / cumulative[rows, None]

    for target_index, target_exposure in enumerate(target_exposures):
        treated = complete_case & (exposure == target_exposure)
        weight = _treated_weight(models, confounders, treated, target_exposure, cumulative)
        D[treated, target_index] += weight * (
            outcome[treated]
            - targeted_stage_predictions[n_missing_confounders][treated, target_index]
        )
    return D


def influence_cross_fitted(outcome, exposure, target_exposures, observed_through_stage,
                           targeted_stage_predictions,
                           exposure_probability, exposure_observed_probability,
                           cumulative_confounder_observed_probability, estimates):
    """Evaluate the efficient influence function for cross-fitted TMLE-A or TMLE-B.

    Same formula as influence_tmle_a and influence_tmle_b, but every row uses
    the probabilities from the models of its own fold, so the inputs are
    per-row held-out arrays rather than fitted models.

    Keyword arguments:
    outcome -- (n,) outcome.
    exposure -- (n,) exposure, np.nan where missing.
    target_exposures -- (n_targets,) target exposure values.
    observed_through_stage -- (n, n_stages+1) boolean cumulative observation masks;
        observed_through_stage[:, 0] is all True and observed_through_stage[:, k] marks rows
        observed through stage k (TMLE-A: n_stages = 1, columns
        [all, all_confounders_observed]).
    targeted_stage_predictions -- dictionary from stage r = 0, ..., n_stages to the (n, n_targets)
        held-out targeted predictions, filled on C_r.
    exposure_probability -- (n, n_targets) held-out
        P(exposure = a_j | confounders, complete_case = 1), filled on complete cases with exposure =
        target_exposures[j].
    exposure_observed_probability -- (n,) held-out P(exposure_observed = 1 | confounders, C_s),
        filled on complete cases.
    cumulative_confounder_observed_probability -- (n, n_stages+1) held-out prod_{h <= k} pi_RLh in
        column k, filled on observed_through_stage[:, k-1]; column 0 is 1.
    estimates -- (n_targets,) cross-fitted estimates.

    Returns:
    D -- (n, n_targets) matrix; column j is the influence function for target target_exposures[j],
        evaluated for every subject.
    """
    n_stages = observed_through_stage.shape[1] - 1
    complete_case = ~np.isnan(exposure) & observed_through_stage[:, n_stages]
    D = targeted_stage_predictions[0] - estimates[None, :]
    for stage in range(1, n_stages + 1):
        rows = observed_through_stage[:, stage]
        D[rows] += (
            targeted_stage_predictions[stage][rows] - targeted_stage_predictions[stage - 1][rows]
        ) / cumulative_confounder_observed_probability[rows, stage, None]
    for target_index, target_exposure in enumerate(target_exposures):
        treated = complete_case & (exposure == target_exposure)
        weight = 1 / (
            exposure_probability[treated, target_index]
            * exposure_observed_probability[treated]
            * cumulative_confounder_observed_probability[treated, n_stages]
        )
        D[treated, target_index] += weight * (
            outcome[treated] - targeted_stage_predictions[n_stages][treated, target_index]
        )
    return D


def wald_inference(estimates, influence, ci_level=0.95):
    """Compute standard errors and Wald confidence intervals from an influence matrix.

    Keyword arguments:
    estimates -- (n_targets,) point estimates.
    influence -- (n, n_targets) influence function values, finite for every subject.
    ci_level -- confidence level, strictly between 0 and 1 (default 0.95).

    Returns:
    inference -- dictionary with estimates (n_targets,); se (n_targets,), sd(D) / sqrt(n) with
        ddof = 1; ci_lower and ci_upper (n_targets,), estimates -/+ z * se; ci_level;
        and influence, the (n, n_targets) matrix itself.
    """
    if not 0 < ci_level < 1:
        raise ValueError('ci_level must be between 0 and 1.')
    estimates = np.asarray(estimates, dtype=float)
    influence = np.asarray(influence, dtype=float)
    if not np.isfinite(influence).all():
        raise ValueError('The influence function must be finite for every subject.')
    n = influence.shape[0]
    se = influence.std(axis=0, ddof=1) / np.sqrt(n)
    z = norm.ppf(.5 + ci_level / 2)
    return {
        'estimates': estimates,
        'se': se,
        'ci_lower': estimates - z * se,
        'ci_upper': estimates + z * se,
        'ci_level': ci_level,
        'influence': influence,
    }


def contrast(inference, weights, ci_level=None):
    """Compute inference for a linear combination sum_j weights[j] * E(Y^{a_j}).

    For example, with a = [1, 0], weights = [1, -1] gives the average treatment
    effect E(Y^1) - E(Y^0). The contrast's influence function is the same
    combination of the columns, so no refitting is needed.

    Keyword arguments:
    inference -- dictionary returned with return_inference=True or
        return_intermediates=True (or by wald_inference). It needs estimates and
        influence; ci_level is read only when the ci_level argument is None.
    weights -- (n_targets,) coefficients, one per target in a.
    ci_level -- confidence level; None reuses inference['ci_level']
        (default None).

    Returns:
    result -- dictionary with the keys of wald_inference: estimates, se,
        ci_lower and ci_upper are scalars for the contrast, ci_level is the
        level used, and influence is the (n, 1) influence matrix of the contrast.
    """
    weights = np.asarray(weights, dtype=float)
    influence = np.asarray(inference['influence'], dtype=float)
    if weights.shape != (influence.shape[1],):
        raise ValueError('weights must have one entry per target in a.')
    level = inference['ci_level'] if ci_level is None else ci_level
    result = wald_inference(np.atleast_1d(weights @ inference['estimates']),
                            (influence @ weights)[:, None], level)
    return {key: (value[0] if key in ('estimates', 'se', 'ci_lower', 'ci_upper')
                  else value)
            for key, value in result.items()}
