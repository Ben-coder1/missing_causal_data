"""Efficient influence functions (EIF) and Wald inference for TMLE-A/TMLE-B.

Both TMLEs are asymptotically linear with the EIF of their identifying
formula as influence function (Wen and McGee, Theorems 1-2), so
    Var(estimate) ~= Var(D) / n,
where D is evaluated at the targeted fit. For one target a the EIF is

TMLE-A (Algorithm 1, joint R_L):
    D = I(R=1, A=a) / (pi_A pi_RA pi_RL) * (Y - T_1*)
        + R_L / pi_RL * (T_1* - T_0*) + T_0* - psi

TMLE-B (Algorithm 2, ordered L_M1, ..., L_Mq, cumulative C_k):
    D = I(R=1, A=a) / (pi_A pi_RA prod_{h<=q} pi_RLh) * (Y - T_q*)
        + sum_{k=1}^q C_k / prod_{h<=k} pi_RLh * (T_k* - T_{k-1}*)
        + T_0* - psi

where pi_A = P(A=a | L, R=1), pi_RA = P(R_A=1 | L, R_L=1) and the pi_RL
terms are the confounder-observation probabilities, all as fitted by the
TMLE. Each targeting step solves one term's estimating equation, so the
empirical mean of D is zero up to the solver tolerance.

The plug-in variance is valid when the nuisance estimators are consistent
at sufficiently fast rates (for flexible learners, typically with
cross-fitting). Under misspecification of one nuisance model the TMLE stays
consistent, but this variance can be off; the bootstrap is then safer.
Probabilities are used without clipping, as everywhere in the package.
"""

import numpy as np
from scipy.stats import norm

from .probability_helpers import predict_class_probability


def _treated_weight(models, L, treated, a_value, pi_RL_product):
    """1 / (pi_A pi_RA prod pi_RL) on the complete cases with A == a."""
    pi_A = predict_class_probability(models['pi_A'], L[treated], a_value)
    pi_RA = predict_class_probability(models['pi_RA'], L[treated], True)
    return 1 / (pi_A * pi_RA * pi_RL_product[treated])


def influence_tmle_a(Y, A, L_O, L_M, a, models, T_1_updated, T_0_updated, estimates):
    """EIF matrix (n, len(a)) for TMLE-A at its targeted fit.

    Inputs are TMLEA's arrays after validation (L_O and L_M two-dimensional,
    np.nan for missing values) and its fitted models and updated predictions,
    as returned with return_intermediates=True.
    """
    R_A = ~np.isnan(A)
    R_L = ~np.isnan(L_M).any(axis=1)
    R = R_A & R_L
    L = np.column_stack((L_O, L_M))
    pi_RL = np.full(len(Y), np.nan)
    pi_RL[R_L] = predict_class_probability(models['pi_RL'], L_O[R_L], True)

    D = T_0_updated - estimates[None, :]
    for j, a_value in enumerate(a):
        D[R_L, j] += (T_1_updated[R_L, j] - T_0_updated[R_L, j]) / pi_RL[R_L]
        treated = R & (A == a_value)
        weight = _treated_weight(models, L, treated, a_value, pi_RL)
        D[treated, j] += weight * (Y[treated] - T_1_updated[treated, j])
    return D


def influence_tmle_b(Y, A, L_O, L_M, a, models, T_updated, estimates):
    """EIF matrix (n, len(a)) for TMLE-B at its targeted fit.

    T_updated is TMLEB's dictionary of updated predictions by stage r
    (0, ..., q); models['pi_RL'] is the list of q stage models.
    """
    q = L_M.shape[1]
    R_A = ~np.isnan(A)
    C_L = np.column_stack((
        np.ones(len(Y), dtype=bool),
        np.logical_and.accumulate(~np.isnan(L_M), axis=1),
    ))
    R = R_A & C_L[:, -1]
    L = np.column_stack((L_O, L_M))

    D = T_updated[0] - estimates[None, :]
    cumulative = np.ones(len(Y))
    for k in range(1, q + 1):
        eligible = C_L[:, k - 1]
        X = np.column_stack((L_O[eligible], L_M[eligible, :k - 1]))
        cumulative[eligible] *= predict_class_probability(models['pi_RL'][k - 1], X, True)
        cumulative[~eligible] = np.nan
        rows = C_L[:, k]
        D[rows] += (T_updated[k][rows] - T_updated[k - 1][rows]) / cumulative[rows, None]

    for j, a_value in enumerate(a):
        treated = R & (A == a_value)
        weight = _treated_weight(models, L, treated, a_value, cumulative)
        D[treated, j] += weight * (Y[treated] - T_updated[q][treated, j])
    return D


def influence_cross_fitted(Y, A, a, C, T_updated, pi_A, pi_RA, pi_RL_cumulative, estimates):
    """EIF matrix (n, len(a)) for the cross-fitted TMLEs (CVTMLEA, CVTMLEB).

    Same formula as influence_tmle_a / influence_tmle_b, but every row uses
    the probabilities from the models of its own fold, so the inputs are
    per-row arrays rather than fitted models. C is the (n, s+1) cumulative
    observation mask (TMLE-A: s = 1, columns [all, R_L]). pi_A has shape
    (n, len(a)) and is filled on complete cases with A == a[j]; pi_RA is
    filled on complete cases; pi_RL_cumulative[:, k] is prod_{h<=k} pi_RLh,
    filled on C[:, k]. T_updated maps stage r = 0, ..., s to (n, len(a))
    held-out targeted predictions.
    """
    s = C.shape[1] - 1
    R = ~np.isnan(A) & C[:, s]
    D = T_updated[0] - estimates[None, :]
    for k in range(1, s + 1):
        rows = C[:, k]
        D[rows] += ((T_updated[k][rows] - T_updated[k - 1][rows])
                    / pi_RL_cumulative[rows, k, None])
    for j, a_value in enumerate(a):
        treated = R & (A == a_value)
        weight = 1 / (pi_A[treated, j] * pi_RA[treated] * pi_RL_cumulative[treated, s])
        D[treated, j] += weight * (Y[treated] - T_updated[s][treated, j])
    return D


def wald_inference(estimates, influence, ci_level=0.95):
    """Standard errors and Wald intervals from an influence matrix.

    Returns a dictionary with estimates, se = sd(D) / sqrt(n), ci_lower,
    ci_upper, ci_level and the influence matrix itself.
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
    """Inference for a linear combination sum_j weights[j] * E(Y^{a_j}).

    For example, with a = [1, 0], weights = [1, -1] gives the average
    treatment effect E(Y^1) - E(Y^0). The contrast's influence function is
    the same combination of the columns, so no refitting is needed.
    Returns the same keys as wald_inference, with scalar values.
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
