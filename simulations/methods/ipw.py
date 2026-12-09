"""(iv) Inverse probability weighted estimators (Web Appendix G).

Each solves P_n{w (Y - psi)} = 0, i.e. psi = sum(w Y) / sum(w), with
    joint/A: w = I(A=a, R=1) / {pi_A pi_RA pi_RL(L_O)}            (G.2, G.4)
    B:       w = I(A=a, R=1) / {pi_A pi_RA prod_k pi_RLk}          (G.6)
Probability models are fitted exactly where the package fits them.
"""

import numpy as np

from .common import fit_classifier, masks, prob


def ipw(data, models, a=1, rng=None):
    """IPW estimate (Hajek form): IPW-A for 'joint' and 'A', IPW-B for 'B'.

    pi_A is fitted on complete cases, pi_RA on rows with all of L_M observed,
    and pi_RL on everyone (A) or stage by stage on rows with the earlier L_M
    columns observed (B).

    Keyword arguments: as methods.run_method; rng is unused.

    Returns:
    {'estimate': float}. Raises ValueError for an unknown identification.
    """
    ident = data.meta['identification']
    R_A, C_L, R = masks(data)
    L_O, L_M, A, Y = data.L_O, data.L_M, data.A, data.Y
    L = np.column_stack((L_O, L_M))
    full_L = C_L[:, -1]
    treated = R & (A == a)
    Lt = L[treated]

    pi_A = fit_classifier(models['pi_A'], L[R], A[R])
    pi_RA = fit_classifier(models['pi_RA'], L[full_L], R_A[full_L])
    denominator = prob(pi_A, Lt, a) * prob(pi_RA, Lt, True)

    if ident in ('joint', 'A'):
        pi_RL = fit_classifier(models['pi_RL'], L_O, full_L)
        denominator *= prob(pi_RL, L_O[treated], True)
        w = 1 / denominator
    elif ident == 'B':
        eligible = np.ones(data.n, bool)
        for k in range(L_M.shape[1]):
            X = np.column_stack((L_O, L_M[:, :k]))
            model = fit_classifier(models['pi_RL'], X[eligible], data.R_L[eligible, k])
            denominator *= prob(model, X[treated], True)
            eligible &= data.R_L[:, k]
        w = 1 / denominator
    else:
        raise ValueError(f'Unknown identification {ident!r}.')
    return {'estimate': float(np.sum(w * Y[treated]) / np.sum(w))}
