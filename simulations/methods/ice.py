"""(iii) Iterative conditional expectation estimators (Web Appendix G).

ICE-Joint / ICE-A: Algorithms 3-4. ICE-B: Algorithm 5.
All share the outcome and backward regression objects from the spec.
"""

import numpy as np

from .common import backward_design, fit_regression, masks, outcome_design


def _initial_outcome(data, models, complete_case, predict_rows, target_exposure):
    """Fit the outcome model on complete cases and predict it at exposure = a.

    Keyword arguments:
    data -- dgp.ObservedData.
    models -- working models (uses 'outcome').
    complete_case -- (n,) bool, complete cases, the rows the outcome is fitted on.
    predict_rows -- (n,) bool, the rows to predict on (those with all of
        missing_confounders observed).
    target_exposure -- exposure level.

    Returns:
    (n,) array: E(outcome | exposure = a, confounders) on predict_rows, NaN elsewhere.
    """
    outcome_model = fit_regression(models['outcome'],
                                   outcome_design(data.exposure[complete_case],
                                                  data.observed_confounders[complete_case],
                                                  data.missing_confounders[complete_case]),
                                   data.outcome[complete_case])
    predictions = np.full(data.n, np.nan)
    rows = predict_rows
    predictions[rows] = outcome_model.predict(outcome_design(np.full(rows.sum(), target_exposure),
                                                             data.observed_confounders[rows],
                                                             data.missing_confounders[rows]))
    return predictions


def ice(data, models, target_exposure=1, rng=None):
    """ICE estimate: ICE-A for 'joint' and 'A' identification, ICE-B for 'B'.

    Keyword arguments: as methods.run_method; rng is unused.

    Returns:
    {'estimate': float}. Raises ValueError for an unknown identification.
    """
    ident = data.meta['identification']
    exposure_observed, observed_through_stage, complete_case = masks(data)
    observed_confounders, missing_confounders = data.observed_confounders, data.missing_confounders

    if ident in ('joint', 'A'):
        each_confounder_observed = observed_through_stage[:, -1]
        outcome_predictions = _initial_outcome(data, models, complete_case,
                                               each_confounder_observed,
                                               target_exposure)
        baseline_model = fit_regression(
            models['backward'],
            backward_design(
                observed_confounders[each_confounder_observed],
                missing_confounders[each_confounder_observed, :0],
            ),
            outcome_predictions[each_confounder_observed],
        )
        baseline_predictions = baseline_model.predict(backward_design(observed_confounders,
                                                                      missing_confounders[:, :0]))
        return {'estimate': float(baseline_predictions.mean())}

    if ident == 'B':
        n_missing_confounders = missing_confounders.shape[1]
        predictions = _initial_outcome(data, models, complete_case,
                                       observed_through_stage[:, n_missing_confounders],
                                       target_exposure)
        for stage in range(n_missing_confounders, 0, -1):
            fit_rows, predict_rows = (
                observed_through_stage[:, stage],
                observed_through_stage[:, stage - 1],
            )
            backward_model = fit_regression(models['backward'],
                                            backward_design(observed_confounders[fit_rows],
                                            missing_confounders[fit_rows, :stage - 1]),
                                            predictions[fit_rows])
            next_stage_predictions = np.full(data.n, np.nan)
            next_stage_predictions[predict_rows] = backward_model.predict(
                backward_design(observed_confounders[predict_rows],
                                missing_confounders[predict_rows, :stage - 1]))
            predictions = next_stage_predictions
        return {'estimate': float(predictions.mean())}

    raise ValueError(f'Unknown identification {ident!r}.')
