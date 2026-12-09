"""Efficient influence functions (EIF) and Wald inference for TMLE-A/TMLE-B.

TMLE-A and TMLE-B are both asymptotically linear with the EIF of their identifying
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
terms are the confounder-observation probabilities, all as fitted by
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


def _treated_weight(models, L, treated, a_value, pi_RL_product):
    """Compute the step 3 weight 1 / (pi_A pi_RA prod pi_RL) on complete cases with A = a.

    Keyword arguments:
    models -- fitted pi models; pi_A and pi_RA are evaluated here.
    L -- (n, p+q) all confounders [L_O, L_M].
    treated -- (n,) boolean mask of complete cases with A equal to a_value.
    a_value -- the target exposure value.
    pi_RL_product -- (n,) product of the confounder-observation probabilities,
        filled at least on the treated rows.

    Returns:
    weights -- (treated.sum(),) inverse-probability weights on the treated rows.
    """
    pi_A = predict_class_probability(models['pi_A'], L[treated], a_value)
    pi_RA = predict_class_probability(models['pi_RA'], L[treated], True)
    return 1 / (pi_A * pi_RA * pi_RL_product[treated])


def influence_tmle_a(Y, A, L_O, L_M, a, models, T_1_updated, T_0_updated, estimates):
    """Evaluate TMLE-A's efficient influence function at its targeted fit.

    See the module docstring for the formula. The inputs are TMLEA's arrays
    after validation and the fitted models and targeted predictions it
    returns with return_intermediates=True.

    Keyword arguments:
    Y -- (n,) outcome.
    A -- (n,) exposure, np.nan where missing.
    L_O -- (n, p) fully observed confounders, two-dimensional.
    L_M -- (n, q) partially missing confounders, two-dimensional, np.nan where
        missing.
    a -- (J,) target exposure values.
    models -- TMLEA's fitted pi models, with keys pi_A, pi_RA and pi_RL.
    T_1_updated -- (n, J) targeted step 3 predictions, filled where every
        confounder is observed.
    T_0_updated -- (n, J) targeted final predictions, filled for every row.
    estimates -- (J,) TMLE-A estimates.

    Returns:
    D -- (n, J) matrix; column j is the influence function for target a[j],
        evaluated for every subject.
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
    """Evaluate TMLE-B's efficient influence function at its targeted fit.

    See the module docstring for the formula.

    Keyword arguments:
    Y -- (n,) outcome.
    A -- (n,) exposure, np.nan where missing.
    L_O -- (n, p) fully observed confounders, two-dimensional.
    L_M -- (n, q) partially missing confounders in stage order, two-dimensional,
        np.nan where missing.
    a -- (J,) target exposure values.
    models -- TMLEB's fitted pi models; pi_RL is the list of q stage models.
    T_updated -- TMLEB's dictionary from stage r = 0, ..., q to the (n, J)
        targeted predictions, filled on C_r.
    estimates -- (J,) TMLE-B estimates.

    Returns:
    D -- (n, J) matrix; column j is the influence function for target a[j],
        evaluated for every subject.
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
    """Evaluate the efficient influence function for cross-fitted TMLE-A or TMLE-B.

    Same formula as influence_tmle_a and influence_tmle_b, but every row uses
    the probabilities from the models of its own fold, so the inputs are
    per-row held-out arrays rather than fitted models.

    Keyword arguments:
    Y -- (n,) outcome.
    A -- (n,) exposure, np.nan where missing.
    a -- (J,) target exposure values.
    C -- (n, s+1) boolean cumulative observation masks; C[:, 0] is all True and
        C[:, k] marks rows observed through stage k (TMLE-A: s = 1, columns
        [all, R_L]).
    T_updated -- dictionary from stage r = 0, ..., s to the (n, J) held-out
        targeted predictions, filled on C_r.
    pi_A -- (n, J) held-out P(A = a_j | L, R = 1), filled on complete cases
        with A = a[j].
    pi_RA -- (n,) held-out P(R_A = 1 | L, C_s), filled on complete cases.
    pi_RL_cumulative -- (n, s+1) held-out prod_{h <= k} pi_RLh in column k,
        filled on C[:, k-1]; column 0 is 1.
    estimates -- (J,) cross-fitted estimates.

    Returns:
    D -- (n, J) matrix; column j is the influence function for target a[j],
        evaluated for every subject.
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
    """Compute standard errors and Wald confidence intervals from an influence matrix.

    Keyword arguments:
    estimates -- (J,) point estimates.
    influence -- (n, J) influence function values, finite for every subject.
    ci_level -- confidence level, strictly between 0 and 1 (default 0.95).

    Returns:
    inference -- dictionary with estimates (J,); se (J,), sd(D) / sqrt(n) with
        ddof = 1; ci_lower and ci_upper (J,), estimates -/+ z * se; ci_level;
        and influence, the (n, J) matrix itself.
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
    weights -- (J,) coefficients, one per target in a.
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
