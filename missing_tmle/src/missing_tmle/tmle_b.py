"""TMLE-B for multiple discrete exposure targets (Algorithm 2)."""

import numpy as np
from .model_dictionaries import AlwaysObserved
from .probability_helpers import (
    make_estimator, fit_exposure_model, fit_exposure_observed_model, fit_probability_model,
    predict_class_probability,
    resolve_estimators,
)
from .outcome_helpers import fit_outcome_model, predict_initial_outcome
from .link_function_suites import (
    LOGISTIC_LINK_FUNCTION_SUITE, estimate_logistic_regression, resolve_regression,
    estimate_fluctuation_brent, check_fluctuation_solution, warn_inverse_link_boundaries,
)
from .influence_functions import influence_tmle_b, wald_inference


def fit_confounder_observed_models(observed_confounders, missing_confounders, estimator='logistic'):
    """Fit TMLE-B's n_missing_confounders confounder-observation models, one per missing_confounders
    column.

    For k = 1, ..., n_missing_confounders, fit
        P(R_Lk = 1 | C_(k-1) = 1, observed_confounders, L_M1, ..., missing_confounders(k-1)),
    where C_0 = 1 and C_k indicates that the first k confounders are observed.
    The fitting rows are those with C_(k-1) = 1, and the response includes both
    observed and missing kth-confounder rows. Neither the current nor later
    confounders enter the predictors. A fresh model is built for each stage;
    supplied objects and inputs are unchanged. Empty fitting samples raise
    ValueError; other estimator errors propagate.

    Keyword arguments:
    observed_confounders -- (n, n_observed_confounders) fully observed confounders; one confounder
        may be (n,).
    missing_confounders -- (n, n_missing_confounders) partially missing confounders, np.nan where
        missing; one confounder may be (n,). The column order defines the stage order.
    estimator -- one registered name or model object with fit and
        predict_proba, reused for every stage, or a list of n_missing_confounders such choices in
        missing_confounders column order (default 'logistic').

    Returns:
    models -- list of n_missing_confounders fitted models in missing_confounders column order. Model
        k-1 is stage k: it predicts P(R_Lk = 1) from features
        [observed_confounders, missing_confounders[:, :k-1]] on rows with C_(k-1) = 1, and is
        AlwaysObserved when every such row has column k observed.
    """
    observed_confounders = np.asarray(observed_confounders, dtype=float)
    missing_confounders = np.asarray(missing_confounders, dtype=float)
    if observed_confounders.ndim == 1:
        observed_confounders = observed_confounders[:, None]
    if missing_confounders.ndim == 1:
        missing_confounders = missing_confounders[:, None]
    if (
        observed_confounders.ndim != 2
        or missing_confounders.ndim != 2
        or len(observed_confounders) != len(missing_confounders)
        or len(observed_confounders) == 0
    ):
        raise ValueError('observed_confounders and missing_confounders must be nonempty tables with equal row counts.')
    if not np.isfinite(observed_confounders).all():
        raise ValueError('observed_confounders must be fully observed and finite.')
    if np.isinf(missing_confounders).any():
        raise ValueError('Use np.nan for missing_confounders values, not infinity.')

    n_missing_confounders = missing_confounders.shape[1]
    if isinstance(estimator, list):
        if len(estimator) != n_missing_confounders:
            raise ValueError(f'estimator must contain one choice per missing_confounders column ({n_missing_confounders}); got {len(estimator)}.')
        choices = estimator
    else:
        choices = [estimator] * n_missing_confounders

    each_confounder_observed = ~np.isnan(missing_confounders)
    eligible = np.ones(len(missing_confounders), dtype=bool)
    models = []
    for stage in range(n_missing_confounders):
        if not eligible.any():
            raise ValueError(f'No subjects have all confounders preceding stage {stage + 1} observed.')
        observed = each_confounder_observed[eligible, stage]
        if observed.all():
            model = AlwaysObserved()
        else:
            X = np.column_stack((observed_confounders[eligible],
                                 missing_confounders[eligible, :stage]))
            model = fit_probability_model(make_estimator(choices[stage]), X, observed,
                                          f'confounder_observed_model stage {stage + 1}')
        models.append(model)
        eligible = eligible & each_confounder_observed[:, stage]
    return models


def target_outcome_predictions(outcome, exposure, confounders, observed_confounders,
                               missing_confounders,
                               complete_case, all_confounders_observed, target_exposures, models,
                               initial_outcome_predictions,
                               link_function_suite, tolerance=None, residual_tolerance=1e-8):
    """Step 3: solve one fluctuation per target and update the outcome predictions where all
    confounders are observed.

    For target a_j the fluctuation is fitted only on complete cases with
    exposure = a_j, with offset g(initial_outcome_predictions) and weight
    1 / (exposure_probability * exposure_observed_probability * prod_k pi_RLk); each pi_RLk sees
    observed_confounders and only the preceding missing_confounders columns. It then updates every
    row with all confounders observed, including rows with exposure missing or different from a_j;
    other rows remain NaN.

    Keyword arguments:
    outcome -- (n,) outcome.
    exposure -- (n,) exposure, np.nan where missing.
    confounders -- (n, n_observed_confounders+n_missing_confounders) all confounders
        [observed_confounders, missing_confounders].
    observed_confounders -- (n, n_observed_confounders) fully observed confounders.
    missing_confounders -- (n, n_missing_confounders) partially missing confounders in stage order.
    complete_case -- (n,) boolean complete-case mask: exposure observed and
        observed_through_stage[:, n_missing_confounders].
    all_confounders_observed -- (n,) boolean mask observed_through_stage[:, n_missing_confounders]
        of rows with all confounders observed; the rows updated.
    target_exposures -- (n_targets,) target exposure values.
    models -- fitted probability models; models['confounder_observed'] is the list of
        n_missing_confounders stage models.
    initial_outcome_predictions -- (n, n_targets) initial predictions from predict_initial_outcome,
        filled on all_confounders_observed.
    link_function_suite -- resolved link function suite; uses link, inverse_link and
        estimate_fluctuation.
    tolerance -- absolute tolerance on each fluctuation, passed to the solver;
        None lets the built-in solvers use 1e-8 (default None).
    residual_tolerance -- bound on each weighted-mean equation error
        (default 1e-8).

    Returns:
    outcome_fluctuation -- (n_targets,) fluctuation for each target, in the order of
        target_exposures.
    targeted_outcome_predictions -- (n, n_targets) targeted predictions, filled on
        all_confounders_observed and NaN elsewhere.
    diagnostics -- list of n_targets dictionaries from check_fluctuation_solution.
    """
    if len(models['confounder_observed']) != missing_confounders.shape[1]:
        raise ValueError('There must be one fitted confounder_observed_model per missing_confounders column.')
    outcome_fluctuation = np.empty(len(target_exposures))
    targeted_outcome_predictions = np.full_like(initial_outcome_predictions, np.nan)
    diagnostics = []

    for target_index, target_exposure in enumerate(target_exposures):
        selected = complete_case & (exposure == target_exposure)
        if not selected.any():
            raise ValueError(f'No complete cases for target {target_exposure!r}.')
        exposure_probability = predict_class_probability(models['exposure'], confounders[selected],
                                                         target_exposure)
        exposure_observed_probability = predict_class_probability(models['exposure_observed'],
                                                                  confounders[selected], True)
        denominator = exposure_probability * exposure_observed_probability
        for stage, model in enumerate(models['confounder_observed']):
            X = np.column_stack((observed_confounders[selected],
                                 missing_confounders[selected, :stage]))
            denominator *= predict_class_probability(model, X, True)
        if np.any(denominator == 0):
            raise ValueError('Targeting probability product underflowed to zero.')
        with np.errstate(over='ignore'):
            weights = 1 / denominator
        if not np.isfinite(weights).all():
            raise ValueError('Targeting weights must be finite; inverse probabilities overflowed.')

        all_offsets = link_function_suite['link'](
            initial_outcome_predictions[all_confounders_observed, target_index]
        )
        if not np.isfinite(all_offsets).all():
            raise ValueError('Initial predictions must have finite link values; no clipping is applied.')
        offset = link_function_suite['link'](initial_outcome_predictions[selected, target_index])
        weighted_outcome_sum = np.sum(weights * outcome[selected])
        outcome_fluctuation[target_index] = link_function_suite['estimate_fluctuation'](
            weighted_outcome_sum, offset, weights, link_function_suite['inverse_link'],
            tolerance=tolerance,
        )
        diagnostics.append(check_fluctuation_solution(
            weighted_outcome_sum, offset, weights, outcome_fluctuation[target_index],
            link_function_suite['inverse_link'], tolerance, residual_tolerance,
        ))

        inverse_link = link_function_suite['inverse_link']
        targeted_outcome_predictions[all_confounders_observed, target_index] = inverse_link(
            all_offsets + outcome_fluctuation[target_index])
        if not np.isfinite(
            targeted_outcome_predictions[all_confounders_observed, target_index]
        ).all():
            raise ValueError('The inverse link overflowed or produced nonfinite outcome predictions.')
        warn_inverse_link_boundaries(
            targeted_outcome_predictions[all_confounders_observed, target_index],
            link_function_suite['inverse_link'],
            f'T_q update for exposure {target_exposure!r}',
        )
    return outcome_fluctuation, targeted_outcome_predictions, diagnostics


def fit_previous_stage(targeted_current_stage, observed_confounders, missing_confounders,
                       observed_through_stage,
                       stage, estimate_regression):
    """Step 4(A): regress the updated targeted_current_stage on
    [1, observed_confounders, missing_confounders[:, :k-1]] to start stage k-1.

    One model is fitted per target on rows with the first k confounders
    observed (observed_through_stage[:, k]).

    Keyword arguments:
    targeted_current_stage -- (n, n_targets) targeted stage-k predictions, finite on
        observed_through_stage[:, k].
    observed_confounders -- (n, n_observed_confounders) fully observed confounders.
    missing_confounders -- (n, n_missing_confounders) partially missing confounders in stage order.
    observed_through_stage -- (n, n_missing_confounders+1) boolean cumulative masks; column k marks
        rows with the first k confounders observed.
    stage -- the stage whose updated predictions are regressed, 1, ..., n_missing_confounders.
    estimate_regression -- resolved fitting function (X, y) returning a model
        whose predict(X) gives means.

    Returns:
    previous_stage_models -- list of n_targets fitted stage k-1 models, one per target.
    initial_previous_stage -- (n, n_targets) initial stage k-1 predictions on the fitting
        sample observed_through_stage[:, k] and NaN elsewhere. target_previous_stage evaluates
        previous_stage_models on observed_through_stage[:, k-1] and returns the updated predictions
        there.
    """
    if not 1 <= stage <= missing_confounders.shape[1]:
        raise ValueError('stage must be between 1 and the number of missing_confounders columns.')
    selected = observed_through_stage[:, stage]
    if not selected.any():
        raise ValueError(f'No subjects have the first {stage} confounders observed.')
    if not np.isfinite(targeted_current_stage[selected]).all():
        raise ValueError('Updated pseudo-outcomes must be finite on the fitting sample.')
    X = np.column_stack((
        np.ones(selected.sum()), observed_confounders[selected],
        missing_confounders[selected, :stage-1],
    ))
    previous_stage_models = []
    initial_previous_stage = np.full_like(targeted_current_stage, np.nan)
    for target_index in range(targeted_current_stage.shape[1]):
        model = estimate_regression(X, targeted_current_stage[selected, target_index])
        previous_stage_models.append(model)
        initial_previous_stage[selected, target_index] = model.predict(X)
    return previous_stage_models, initial_previous_stage


def target_previous_stage(targeted_current_stage, initial_previous_stage, previous_stage_models,
                          observed_confounders, missing_confounders, observed_through_stage, stage,
                          models,
                          link_function_suite,
                          tolerance=None, residual_tolerance=1e-8):
    """Step 4(B): target T_(k-1), fitting on C_k and predicting on C_(k-1).

    The fluctuation uses the updated targeted_current_stage as the response, offset
    g(initial_previous_stage) and weight 1 / prod_{h=1}^k pi_RLh. No exposure
    probability or exposure-observation factor enters. The stage k-1 models
    are then evaluated, and updated, on every row with the first k-1
    confounders observed.

    Keyword arguments:
    targeted_current_stage -- (n, n_targets) targeted stage-k predictions, finite on
        observed_through_stage[:, k].
    initial_previous_stage -- (n, n_targets) initial stage k-1 predictions from
        fit_previous_stage, filled on observed_through_stage[:, k].
    previous_stage_models -- list of n_targets fitted stage k-1 models from fit_previous_stage.
    observed_confounders -- (n, n_observed_confounders) fully observed confounders.
    missing_confounders -- (n, n_missing_confounders) partially missing confounders in stage order.
    observed_through_stage -- (n, n_missing_confounders+1) boolean cumulative masks.
    stage -- the stage whose updated predictions are the response, 1, ..., n_missing_confounders.
    models -- fitted probability models; models['confounder_observed'] must hold all
        n_missing_confounders stage models, of which the first k are used.
    link_function_suite -- resolved link function suite; uses link, inverse_link and
        estimate_fluctuation.
    tolerance -- absolute tolerance on each fluctuation, passed to the solver;
        None lets the built-in solvers use 1e-8 (default None).
    residual_tolerance -- bound on each weighted-mean equation error
        (default 1e-8).

    Returns:
    previous_stage_fluctuation -- (n_targets,) fluctuation for each target column.
    targeted_previous_stage -- (n, n_targets) targeted stage k-1 predictions, filled on
        observed_through_stage[:, k-1] and NaN elsewhere.
    diagnostics -- list of n_targets dictionaries from check_fluctuation_solution.
    """
    if not 1 <= stage <= missing_confounders.shape[1]:
        raise ValueError('stage must be between 1 and the number of missing_confounders columns.')
    if len(models['confounder_observed']) != missing_confounders.shape[1]:
        raise ValueError('There must be one fitted confounder_observed_model per missing_confounders column.')
    selected = observed_through_stage[:, stage]
    predict_on = observed_through_stage[:, stage-1]
    if not selected.any():
        raise ValueError(f'No subjects have the first {stage} confounders observed.')
    if not np.isfinite(targeted_current_stage[selected]).all():
        raise ValueError('Updated pseudo-outcomes must be finite on the fitting sample.')

    denominator = np.ones(selected.sum())
    for earlier_stage in range(stage):
        X = np.column_stack((observed_confounders[selected],
                             missing_confounders[selected, :earlier_stage]))
        denominator *= predict_class_probability(models['confounder_observed'][earlier_stage], X,
                                                 True)
    if np.any(denominator == 0):
        raise ValueError('Targeting probability product underflowed to zero.')
    with np.errstate(over='ignore'):
        weights = 1 / denominator
    if not np.isfinite(weights).all():
        raise ValueError('Targeting weights must be finite; inverse probabilities overflowed.')

    X_predict = np.column_stack((
        np.ones(predict_on.sum()), observed_confounders[predict_on],
        missing_confounders[predict_on, :stage-1],
    ))
    previous_stage_fluctuation = np.empty(len(previous_stage_models))
    targeted_previous_stage = np.full_like(initial_previous_stage, np.nan)
    diagnostics = []
    for target_index, model in enumerate(previous_stage_models):
        offset = link_function_suite['link'](initial_previous_stage[selected, target_index])
        all_offsets = link_function_suite['link'](model.predict(X_predict))
        if not np.isfinite(offset).all() or not np.isfinite(all_offsets).all():
            raise ValueError('Initial predictions must have finite link values; no clipping is applied.')
        weighted_outcome_sum = np.sum(weights * targeted_current_stage[selected, target_index])
        previous_stage_fluctuation[target_index] = link_function_suite['estimate_fluctuation'](
            weighted_outcome_sum, offset, weights, link_function_suite['inverse_link'],
            tolerance=tolerance,
        )
        diagnostics.append(check_fluctuation_solution(
            weighted_outcome_sum, offset, weights, previous_stage_fluctuation[target_index],
            link_function_suite['inverse_link'], tolerance, residual_tolerance,
        ))
        targeted_previous_stage[predict_on, target_index] = link_function_suite['inverse_link'](
            all_offsets + previous_stage_fluctuation[target_index]
        )
        if not np.isfinite(targeted_previous_stage[predict_on, target_index]).all():
            raise ValueError('The inverse link overflowed or produced nonfinite backward predictions.')
        warn_inverse_link_boundaries(
            targeted_previous_stage[predict_on, target_index], link_function_suite['inverse_link'],
            f'T_{stage-1} update for target column {target_index}',
        )
    return previous_stage_fluctuation, targeted_previous_stage, diagnostics


def TMLEB(outcome, exposure, observed_confounders, missing_confounders, target_exposures,
          estimators=None, link_function_suite=None,
          tolerance=None, return_intermediates=False, residual_tolerance=1e-8,
          return_inference=False, ci_level=0.95, probability_bound=None):
    """Estimate E(Y^a) for each requested exposure with TMLE-B (Algorithm 2).

    Inputs follow TMLEA, but the missing_confounders columns define an ordered sequence of
    n_missing_confounders partially observed confounders. each_confounder_observed has shape
    (n, n_missing_confounders), with each_confounder_observed[:, k-1] marking rows where column k
    alone is observed; observed_through_stage has shape (n, n_missing_confounders+1), with column 0
    all True and column k marking rows where the first k columns are all observed. complete_case
    selects complete exposure and confounder rows.

    Step 2 fits one outcome model on complete_case, then predicts initial_outcome_predictions for
    each target wherever observed_through_stage[:, n_missing_confounders] is True, including rows
    with missing exposure. Step
    3 targets these predictions with one fluctuation per target and weights from
    the exposure, exposure_observed and all n_missing_confounders confounder_observed models. Step 4
    is a backward loop over k = n_missing_confounders, ..., 1, alternating regression (A) and
    targeting (B); each A step uses the preceding updated predictions, and B expands predictions
    from C_k to C_(k-1). Step 5 averages the final targeted baseline predictions over all subjects.

    Keyword arguments:
    outcome -- (n,) outcome, fully observed and finite.
    exposure -- (n,) exposure, np.nan where missing.
    observed_confounders -- (n, n_observed_confounders) fully observed confounders; one confounder
        may be (n,).
    missing_confounders -- (n, n_missing_confounders) partially missing confounders, np.nan where
        missing; the column order is the stage order. One confounder may be (n,).
    target_exposures -- (n_targets,) distinct target exposure values, or a single value; each must
        occur among complete cases. Results follow this order.
    estimators -- dictionary with any of the keys exposure, exposure_observed,
        confounder_observed, outcome and backward, as in TMLEA. confounder_observed may be one name
        or model, refitted independently for all n_missing_confounders stages, or a list of
        n_missing_confounders names or models in missing_confounders column order. backward takes
        what link_function_suite's estimate_backward_model takes, including a list of
        n_missing_confounders choices. Omitted keys use logistic models, regardless of
        n_missing_confounders (default None).
    link_function_suite -- dictionary as in TMLEA; estimate_outcome_model takes
        precedence over regression for the outcome model. estimate_backward_model
        optionally overrides the backward regressions: one name, model or
        fitting function for every backward stage, or a list of n_missing_confounders such choices,
        where entry r estimates T_r for r = 0, ..., n_missing_confounders-1 (so the list is used in
        reverse order). Entries may mix names and model objects; omitted
        overrides use regression. Supplied model objects are copied for every
        fit, including separate fits for each target. Backward regressions must
        accept fractional pseudo-outcomes and predict means. The default
        logistic outcome estimator requires binary outcome (default None).
    tolerance -- absolute tolerance on each fluctuation, passed to the solver;
        None lets the built-in solvers use 1e-8 (default None).
    return_intermediates -- return a dictionary with the fitting state as well
        as the estimates (default False).
    residual_tolerance -- bound on the weighted-mean equation error checked
        after every solve (default 1e-8).
    return_inference -- return a dictionary with Wald inference (default
        False).
    ci_level -- confidence level of the Wald intervals (default 0.95).
    probability_bound -- as in TMLEA (default None).

    Returns:
    estimates -- by default, a (n_targets,) array in the order of target_exposures, the mean of
        targeted_baseline_predictions over all subjects.
    With return_inference=True, a dictionary with estimates, se, ci_lower,
        ci_upper, ci_level, influence and target_exposures, as in TMLEA.
    With return_intermediates=True, a dictionary with all of those keys and
        targeting_diagnostics: step_3 (one diagnostic per target) and step_4
            (a dictionary keyed by the updated stage r, one diagnostic per
            target);
        models: the fitted probability models, with confounder_observed the list of
            n_missing_confounders stage models;
        outcome_model: the fitted outcome model;
        initial_outcome_predictions, targeted_outcome_predictions: (n, n_targets) step 2 and step 3
            predictions, NaN outside C_q;
        outcome_fluctuation: (n_targets,) step 3 fluctuations;
        backward_models: dictionary from stage r = 0, ..., n_missing_confounders-1 to its list of
            n_targets backward models;
        backward_fluctuations: dictionary from stage r = 0, ..., n_missing_confounders-1 to its
            (n_targets,) fluctuations;
        initial_stage_predictions: dictionary from stage r = 0, ..., n_missing_confounders to
            (n, n_targets) initial predictions; stage n_missing_confounders is filled on C_q and
            stage r < n_missing_confounders on C_(r+1), the sample its regression was fitted on, and
            NaN elsewhere;
        targeted_stage_predictions: dictionary from stage r = 0, ..., n_missing_confounders to
            (n, n_targets) targeted predictions, filled on C_r and NaN elsewhere;
        initial_baseline_predictions, targeted_baseline_predictions: initial_stage_predictions[0]
            and targeted_stage_predictions[0]; targeted_baseline_predictions is filled for every
            subject;
        link_function_suite: a copy of the resolved suite, with estimate_backward_model
            the list of n_missing_confounders backward fitting functions.
    """
    outcome = np.asarray(outcome, dtype=float)
    exposure = np.asarray(exposure, dtype=float)
    observed_confounders = np.asarray(observed_confounders, dtype=float)
    missing_confounders = np.asarray(missing_confounders, dtype=float)
    estimator_choices, link_function_suite = resolve_estimators(
        estimators, link_function_suite, probability_bound)
    target_exposures = np.atleast_1d(np.asarray(target_exposures))
    if observed_confounders.ndim == 1:
        observed_confounders = observed_confounders[:, None]
    if missing_confounders.ndim == 1:
        missing_confounders = missing_confounders[:, None]

    if outcome.ndim != 1 or exposure.shape != outcome.shape or len(outcome) == 0:
        raise ValueError('outcome and exposure must be nonempty 1D arrays of equal length.')
    if (
        observed_confounders.ndim != 2
        or missing_confounders.ndim != 2
        or len(observed_confounders) != len(outcome)
        or len(missing_confounders) != len(outcome)
    ):
        raise ValueError('observed_confounders and missing_confounders must have one row per subject.')
    if not np.isfinite(outcome).all() or not np.isfinite(observed_confounders).all():
        raise ValueError('outcome and observed_confounders must be fully observed and finite.')
    if np.isinf(exposure).any() or np.isinf(missing_confounders).any():
        raise ValueError('Use np.nan for missing values, not infinity.')
    if (
        target_exposures.ndim != 1
        or target_exposures.size == 0
        or np.unique(target_exposures).size != target_exposures.size
    ):
        raise ValueError('a must be a nonempty 1D array of distinct targets.')

    if link_function_suite is None:
        link_function_suite = LOGISTIC_LINK_FUNCTION_SUITE.copy()
    if not isinstance(link_function_suite, dict):
        raise TypeError('link_function_suite must be a dictionary.')
    link_function_suite = link_function_suite.copy()
    link_function_suite.setdefault('estimate_fluctuation', estimate_fluctuation_brent)
    link_function_suite['estimate_outcome_model'] = resolve_regression(link_function_suite,
                                                                       'estimate_outcome_model')
    n_missing_confounders = missing_confounders.shape[1]
    backward_choices = link_function_suite.get('estimate_backward_model',
                                               link_function_suite.get('regression'))
    if isinstance(backward_choices, list):
        if len(backward_choices) != n_missing_confounders:
            raise ValueError(f'estimate_backward_model must contain one choice per backward stage ({n_missing_confounders}).')
    else:
        backward_choices = [backward_choices] * n_missing_confounders
    backward_regressions = [
        resolve_regression({'estimate_backward_model': choice}, 'estimate_backward_model')
        for choice in backward_choices
    ]
    link_function_suite['estimate_backward_model'] = backward_regressions
    for name in ('link', 'inverse_link', 'estimate_fluctuation'):
        if not callable(link_function_suite.get(name)):
            raise ValueError(f'link_function_suite must provide callable {name!r}.')
    if (link_function_suite['estimate_outcome_model'] is estimate_logistic_regression
            and not np.isin(outcome, [0, 1]).all()):
        raise ValueError('The default logistic outcome estimator requires binary outcome.')

    exposure_observed = ~np.isnan(exposure)
    each_confounder_observed = ~np.isnan(missing_confounders)
    observed_through_stage = np.column_stack((
        np.ones(len(outcome), dtype=bool),
        np.logical_and.accumulate(each_confounder_observed, axis=1),
    ))
    complete_case = exposure_observed & observed_through_stage[:, -1]
    confounders = np.column_stack((observed_confounders, missing_confounders))
    if not np.isin(target_exposures, exposure[complete_case]).all():
        raise ValueError('Each requested target must occur among complete cases.')


    models = {
        'exposure': fit_exposure_model(exposure, confounders, complete_case,
                                       estimator_choices['exposure']),
        'exposure_observed': fit_exposure_observed_model(exposure_observed, confounders,
                                                         observed_through_stage[:, -1],
                                                         estimator_choices['exposure_observed']),
        'confounder_observed': fit_confounder_observed_models(observed_confounders,
                                                              missing_confounders,
                                                              estimator_choices['confounder_observed']),
    }

    # Step 2: one complete-case outcome fit, with predictions for each target.
    outcome_model = fit_outcome_model(outcome, exposure, confounders, complete_case,
                                      link_function_suite)
    initial_outcome_predictions = predict_initial_outcome(outcome_model, confounders,
                                                          observed_through_stage[:, -1],
                                                          target_exposures)

    # Step 3: target the outcome predictions with sequential observation weights.
    outcome_fluctuation, targeted_outcome_predictions, diagnostics_q = target_outcome_predictions(
        outcome, exposure, confounders, observed_confounders, missing_confounders, complete_case,
        observed_through_stage[:, -1], target_exposures, models, initial_outcome_predictions,
        link_function_suite, tolerance, residual_tolerance,
    )

    # Step 4: alternate regression (A) and targeting (B), feeding each updated stage into the next
    # fit.
    backward_models = {}
    initial_stage_predictions = {n_missing_confounders: initial_outcome_predictions}
    targeted_stage_predictions = {n_missing_confounders: targeted_outcome_predictions}
    backward_fluctuations = {}
    diagnostics_backward = {}
    for stage in range(n_missing_confounders, 0, -1):
        backward_models[stage-1], initial_stage_predictions[stage-1] = fit_previous_stage(
            targeted_stage_predictions[stage], observed_confounders, missing_confounders,
            observed_through_stage,
            stage,
            backward_regressions[stage-1],
        )
        (
            backward_fluctuations[stage - 1],
            targeted_stage_predictions[stage - 1],
            diagnostics_backward[stage - 1],
        ) = target_previous_stage(
            targeted_stage_predictions[stage],
            initial_stage_predictions[stage - 1],
            backward_models[stage - 1],
            observed_confounders,
            missing_confounders,
            observed_through_stage,
            stage,
            models,
            link_function_suite,
            tolerance,
            residual_tolerance,
        )

    # Step 5: empirical average of the final predictions over all subjects.
    estimates = targeted_stage_predictions[0].mean(axis=0)
    if not (return_intermediates or return_inference):
        return estimates

    inference = wald_inference(estimates, influence_tmle_b(
        outcome, exposure, observed_confounders, missing_confounders, target_exposures, models,
        targeted_stage_predictions, estimates,
    ), ci_level)
    if not return_intermediates:
        return dict(inference, target_exposures=target_exposures.copy())

    return {
        **inference,
        'estimates': estimates,
        'targeting_diagnostics': {'step_3': diagnostics_q, 'step_4': diagnostics_backward},
        'target_exposures': target_exposures.copy(),
        'models': models,
        'outcome_model': outcome_model,
        'initial_outcome_predictions': initial_outcome_predictions,
        'outcome_fluctuation': outcome_fluctuation,
        'targeted_outcome_predictions': targeted_outcome_predictions,
        'backward_models': backward_models,
        'initial_stage_predictions': initial_stage_predictions,
        'backward_fluctuations': backward_fluctuations,
        'targeted_stage_predictions': targeted_stage_predictions,
        'initial_baseline_predictions': initial_stage_predictions[0],
        'targeted_baseline_predictions': targeted_stage_predictions[0],
        'link_function_suite': link_function_suite.copy(),
    }
