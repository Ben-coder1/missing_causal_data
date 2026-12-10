"""Initial outcome fitting and prediction shared by TMLE-A and TMLE-B."""

import numpy as np


def fit_outcome_model(outcome, exposure, confounders, complete_case, link_function_suite):
    """Fit the initial outcome model on complete cases, with predictors
    [1, exposure, confounders].

    Keyword arguments:
    outcome -- (n,) outcome.
    exposure -- (n,) exposure, np.nan where missing.
    confounders -- (n, n_observed_confounders+n_missing_confounders) all confounders
        [observed_confounders, missing_confounders], np.nan where missing.
    complete_case -- (n,) boolean complete-case mask: exposure observed and every confounder
        observed. Only these rows are used.
    link_function_suite -- resolved link function suite; its estimate_outcome_model
        fitting function (X, y) is called.

    Returns:
    outcome_model -- fitted model whose predict(X) gives
        E(outcome | exposure, confounders, complete_case = 1) on the outcome-mean scale for X with
        columns [1, exposure, confounders].
    """
    X = np.column_stack((np.ones(complete_case.sum()), exposure[complete_case],
                         confounders[complete_case]))
    return link_function_suite['estimate_outcome_model'](X, outcome[complete_case])


def predict_initial_outcome(outcome_model, confounders, all_confounders_observed, target_exposures):
    """Predict E(outcome | exposure = a_j, confounders, complete_case = 1) for each target wherever
    all confounders are observed.

    The prediction sets exposure to each target in turn, so it is made on every row of
    the mask, including rows whose exposure is missing or differs from the target.
    TMLE-A and TMLE-B both use these as their initial outcome predictions.

    Keyword arguments:
    outcome_model -- fitted outcome model from fit_outcome_model.
    confounders -- (n, n_observed_confounders+n_missing_confounders) all confounders
        [observed_confounders, missing_confounders], np.nan where missing.
    all_confounders_observed -- (n,) boolean mask of the rows to predict on, normally the rows with
        every confounder observed (TMLE-B passes observed_through_stage[:, -1]; the cross-fitted
        versions pass a fold's rows within that mask).
    target_exposures -- (n_targets,) target exposure values.

    Returns:
    initial_outcome_predictions -- (n, n_targets) array; column j holds the predictions at exposure
        = target_exposures[j] on the all_confounders_observed rows and NaN elsewhere.
    """
    initial_outcome_predictions = np.full((len(confounders), len(target_exposures)), np.nan)
    for target_index, target_exposure in enumerate(target_exposures):
        X = np.column_stack((
            np.ones(all_confounders_observed.sum()),
            np.full(all_confounders_observed.sum(), target_exposure),
            confounders[all_confounders_observed],
        ))
        initial_outcome_predictions[all_confounders_observed, target_index] = outcome_model.predict(
            X
        )
    return initial_outcome_predictions
