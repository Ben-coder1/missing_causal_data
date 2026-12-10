# missing_tmle

TMLE-A and TMLE-B, and their cross-fitted versions CV-TMLE-A and CV-TMLE-B, for
$\mathbb{E}[Y^{a}]$ when the exposure $A$ and some confounders ($L_M$) can be missing.

TMLE-A and TMLE-B implement Algorithms 1 and 2 of Wen and McGee (2026).
[Estimating average causal effects with incomplete exposure and confounders,
Journal of Causal Inference, 14(1), 20230083](https://doi.org/10.1515/jci-2023-0083).

## Installation

From the repository root, run this command in the Python environment you plan
to use. It installs the package and its dependencies. The editable install
uses the source code in your checkout.

```bash
python -m pip install -e ./missing_tmle
```

## Example calls

Pass your outcome, exposure, and two confounder arrays. `outcome` (Y) and
`observed_confounders` (L_O) are fully observed. Use `np.nan` for missing
entries in `exposure` (A) and `missing_confounders` (L_M).
`split_confounders` can split a confounder table into the two arrays.

The first two calls return $\mathbb{E}[Y^{0}]$ and $\mathbb{E}[Y^{1}]$ in that order.

```python
from missing_tmle import TMLEA, TMLEB, CVTMLEB, contrast

estimates_a = TMLEA(outcome, exposure, observed_confounders, missing_confounders,
                    target_exposures=[0, 1])
estimates_b = TMLEB(outcome, exposure, observed_confounders, missing_confounders,
                    target_exposures=[0, 1])

# Cross-fitted estimates with estimated standard errors and confidence intervals.
result = CVTMLEB(outcome, exposure, observed_confounders, missing_confounders,
                 target_exposures=[0, 1], folds=5, random_state=0, return_inference=True)
difference = contrast(result, [-1, 1])
```

The contrast estimates $\mathbb{E}[Y^{1}] - \mathbb{E}[Y^{0}]$.

## Estimator signatures and parameters

```python
def TMLEA(
    outcome, exposure, observed_confounders, missing_confounders, target_exposures,
    estimators=None, link_function_suite=None, tolerance=None,
    return_intermediates=False, residual_tolerance=1e-8, return_inference=False,
    ci_level=0.95, probability_bound=None,
): ...

def TMLEB(
    outcome, exposure, observed_confounders, missing_confounders, target_exposures,
    estimators=None, link_function_suite=None, tolerance=None,
    return_intermediates=False, residual_tolerance=1e-8, return_inference=False,
    ci_level=0.95, probability_bound=None,
): ...

def CVTMLEA(
    outcome, exposure, observed_confounders, missing_confounders, target_exposures,
    folds=5, random_state=None, estimators=None, link_function_suite=None,
    tolerance=None, return_intermediates=False, residual_tolerance=1e-8,
    return_inference=False, ci_level=0.95, groups=None, probability_bound=None,
): ...

def CVTMLEB(
    outcome, exposure, observed_confounders, missing_confounders, target_exposures,
    folds=5, random_state=None, estimators=None, link_function_suite=None,
    tolerance=None, return_intermediates=False, residual_tolerance=1e-8,
    return_inference=False, ci_level=0.95, lookback=None, groups=None,
    probability_bound=None,
): ...
```

### Shared parameters

| Parameter | Description |
|---|---|
| `outcome` | One outcome per row, fully observed and finite. The default logistic outcome model requires a binary outcome. |
| `exposure` | One discrete exposure value per row. Use `np.nan` for missing values. |
| `observed_confounders` | Fully observed confounders, with one column per variable. A single confounder may be a one-dimensional array. |
| `missing_confounders` | Potentially missing confounders, with one column per variable and `np.nan` for missing values. A single confounder may be a one-dimensional array. For TMLE-B, column order determines which earlier values can enter each stage's regression. |
| `target_exposures` | One exposure value or an ordered list of distinct values. Each target must occur among rows with observed exposure and all confounders observed. Estimates follow the supplied order. |
| `estimators` | Optional dictionary with keys `exposure`, `exposure_observed`, `confounder_observed`, `outcome`, and `backward`. Supported choices are described under [Using scikit-learn models](#using-scikit-learn-models). |
| `link_function_suite` | Optional dictionary that configures the outcome and backward regressions and how their predictions are targeted. See [Using the link-function suite](#using-the-link-function-suite). |
| `tolerance` | Absolute tolerance for the fluctuation solver. The built-in solvers use `1e-8` when it is `None`. |
| `residual_tolerance` | Maximum weighted-mean error accepted after each fluctuation solve, including solves from custom solvers. |
| `return_inference` | Return a dictionary with point estimates, estimated standard errors, Wald confidence intervals, estimated influence-function values, and target exposures. |
| `return_intermediates` | Add fitted models, predictions, fluctuations, and targeting diagnostics to the inference dictionary. |
| `ci_level` | Confidence level of the Wald intervals, such as `0.95` for 95% intervals. |
| `probability_bound` | Optional bound `b` between 0 and 0.5. Clips model probabilities to `[b, 1 - b]` and renormalizes multiclass probabilities. Observation probabilities known to be one stay at one. |

With the default return options, each estimator returns a NumPy array with
one estimate per target exposure. When inference is returned, `result["se"]`
contains an estimated standard error for each target. It is the sample
standard deviation of that target's estimated influence-function values
divided by $\sqrt{n}$, where $n$ is the number of subjects.

### Cross-fitting parameters

| Parameter | Description |
|---|---|
| `folds` | An integer, one fold label per row, or a scikit-learn splitter. Each row must be held out once, and each training set must contain complete cases at every target exposure. |
| `random_state` | Seed or NumPy random generator for fold assignment when `folds` is an integer. |
| `groups` | One group label per row for a splitter such as `GroupKFold`. Standard errors still treat rows as independent. |
| `lookback` | CV-TMLE-B only. An optional list of integers, one per potentially missing confounder. At stage $k$, an entry $h$ uses the first $k-h$ potentially missing confounders as predictors for the observation model and the corresponding backward regression. The default uses all $k-1$ earlier columns. |

## What cross-fitting changes

- **TMLE-A and TMLE-B** fit each nuisance model on all eligible rows and use
  the resulting predictions for targeting.
- **CV-TMLE-A and CV-TMLE-B** split the data into folds. For each fold, they fit
  the nuisance models on eligible rows outside that fold and predict for the
  held-out rows. At each targeting step, they pool the eligible held-out rows
  across folds to solve for one fluctuation per target exposure. The final
  estimate averages the targeted held-out predictions.

## How TMLE-A and TMLE-B model confounder missingness

- **TMLE-A** fits one regression of the indicator that all columns of
  `missing_confounders` are observed on `observed_confounders`.
- **TMLE-B** fits a separate regression for each column in the order supplied.
  At stage $k$, the binary response $R_{L_k}$ indicates whether the $k$th
  confounder is observed. Its predictors are $L_O$ and the **values of the
  previous confounders** $L_{M,1}, \ldots, L_{M,k-1}$. The regression is fit
  on rows where all of those previous confounders are observed.

For example, the second TMLE-B regression learns whether $L_{M,2}$ is
observed from $L_O$ and the value of $L_{M,1}$, using rows where $L_{M,1}$
is observed.

The same distinction applies within each fold. **CV-TMLE-A** fits one
confounder-observation regression for the whole block. **CV-TMLE-B** fits one
per column, using the earlier confounder values as predictors by default.
Set `lookback` to use a shorter prefix of those earlier columns.

## Using scikit-learn models

**Probability models** (`estimators={'exposure': ..., 'exposure_observed': ...,
'confounder_observed': ...}`): any
classifier with `fit`, `predict_proba` and `classes_`, including Pipelines,
`GridSearchCV`, `StackingClassifier` and `CalibratedClassifierCV`. Each model is
cloned before every fit, so one object can be reused. With the default
`probability_bound=None`, a predicted probability of exactly 0 stops the fit.

**Outcome and backward regressions** (`estimators` keys `outcome` and `backward`,
or `link_function_suite` entries `regression`, `estimate_outcome_model`,
`estimate_backward_model`): any object with `fit` and a
`predict` that returns means (not labels or link values), or a fitting
function. The backward regressions get fractional responses in [0, 1], and with
the default logit link their predictions must lie strictly inside (0, 1).

### What each model predicts and how it is trained

The table uses $A$ for `exposure`, $Y$ for `outcome`, $L_O$ for
`observed_confounders`, and $L_M$ for `missing_confounders`. Complete cases
have $A$ and every column of $L_M$ observed. Predictors are listed in the
order the model receives them. For observation models, the response is
`True` for observed and `False` for missing. When every eligible response is
`True`, the package uses a constant observation probability of one.

| `estimators` key | What it estimates | Predictors ($X$) | Training response ($y$) | Training rows |
|---|---|---|---|---|
| `exposure` | Probability of each exposure level | $L_O$, $L_M$ | Observed exposure value $A$ | Complete cases |
| `exposure_observed` | Probability that the exposure is observed | $L_O$, $L_M$ | Whether $A$ is observed | Rows with all of $L_M$ observed |
| `confounder_observed`, TMLE-A | Probability that the whole $L_M$ block is observed | $L_O$ | Whether every column of $L_M$ is observed | All rows |
| `confounder_observed`, TMLE-B stage $k$ | Probability that confounder $k$ is observed given that the earlier confounders are observed | $L_O$, first $k-1$ columns of $L_M$ | Whether confounder $k$ is observed | Rows with the first $k-1$ columns of $L_M$ observed |
| `outcome` | Initial mean outcome given exposure and confounders | $1$, $A$, $L_O$, $L_M$ | Observed outcome $Y$ | Complete cases |
| `backward`, TMLE-A | Initial mean of the targeted outcome predictions given $L_O$, for each target exposure | $1$, $L_O$ | Targeted $T_1$ prediction at the target exposure | Rows with all of $L_M$ observed |
| `backward`, TMLE-B stage $k-1$ | Initial mean of the targeted stage-$k$ predictions given the predictors for stage $k-1$, for each target exposure | $1$, $L_O$, first $k-1$ columns of $L_M$ | Targeted stage-$k$ prediction at the target exposure | Rows with the first $k$ columns of $L_M$ observed |

The outcome and backward regressions get a constant column of ones first.
scikit-learn models fit their own intercept, so the column is harmless, but
you can drop it with `ColumnTransformer([('intercept', 'drop', [0])],
remainder='passthrough')`. CV-TMLE-B's `lookback` can shorten the list of
earlier confounders used as predictors. In CV-TMLE-A and CV-TMLE-B, each
model is fitted on the eligible rows in its training fold. Each backward
regression uses that fold's own targeted training predictions as its response.

### Using the link-function suite

`link_function_suite` configures the outcome and backward regressions in the
table above and the targeting update applied to their predictions. The
exposure and observation classifiers are configured through `estimators`.

| Suite key | What it controls |
|---|---|
| `regression` | Shared learner for the initial outcome and backward regressions. |
| `estimate_outcome_model` | Overrides the shared learner for the initial outcome regression. |
| `estimate_backward_model` | Overrides the shared learner for the backward regressions. |
| `link` | Maps an initial mean prediction to the scale where targeting adds the fluctuation. |
| `inverse_link` | Maps the adjusted prediction back to the outcome mean scale. |
| `estimate_fluctuation` | Optional solver for the fluctuation that satisfies the weighted targeting equation. |

For an initial prediction $\hat{\mu}$, targeting returns
$g^{-1}(g(\hat{\mu}) + \epsilon)$, where $g$ is the link and $\epsilon$ is
the fitted fluctuation. The default suite uses logistic regressions, the
logit and inverse-logit, and Brent's method to solve for $\epsilon$.

Supply each stage-specific learner in one place. Use `estimators['outcome']`
or `link_function_suite['estimate_outcome_model']` for the outcome learner, and
`estimators['backward']` or `link_function_suite['estimate_backward_model']` for
the backward learner.

### Example: exposure model with two-way interactions

The package passes raw columns only: it adds no interactions, splines or
other transformations. To fit a different model, put the feature steps and the
classifier in a scikit-learn `Pipeline` and pass the pipeline. This example
fits the exposure model in TMLE-A using logistic regression with main effects
and all two-way interactions:

```python
from missing_tmle import TMLEA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

interactions_logistic = make_pipeline(
    PolynomialFeatures(degree=2, interaction_only=True, include_bias=False),
    LogisticRegression(max_iter=1000),
)
estimates = TMLEA(
    outcome, exposure, observed_confounders, missing_confounders,
    target_exposures=[0, 1],
    estimators={'exposure': interactions_logistic},
)
```

The confounder_observed model for stage k sees fewer columns than the exposure
model (see the table above), so a
pipeline that picks columns by position, like the next example, suits only
the models whose columns it names.

### Example: different features for different columns

Columns are chosen by position. Here the exposure and exposure_observed models
use splines for the continuous columns of [observed_confounders,
missing_confounders] and pass the binary ones through:

```python
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

continuous, binary = [0, 1, 3], [2]   # positions in [observed_confounders, missing_confounders]
spline_logistic = make_pipeline(
    ColumnTransformer([('spline', SplineTransformer(n_knots=5), continuous),
                       ('binary', 'passthrough', binary)]),
    LogisticRegression(C=1.0, max_iter=1000),
)
estimates = TMLEA(outcome, exposure, observed_confounders, missing_confounders,
                  target_exposures=[0, 1],
                  estimators={'exposure': spline_logistic, 'exposure_observed': spline_logistic})
```

### Fractional responses for the backward regressions

scikit-learn's classifiers reject fractional responses, and its regressors do
not keep predictions inside (0, 1). `FractionalClassifierRegressor` wraps a
classifier that accepts `sample_weight` (or a Pipeline ending in one), so it
can be used for the outcome and backward regressions:

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from missing_tmle import FractionalClassifierRegressor, LOGISTIC_LINK_FUNCTION_SUITE

suite = dict(LOGISTIC_LINK_FUNCTION_SUITE,
             regression=FractionalClassifierRegressor(HistGradientBoostingClassifier()))
estimates = TMLEB(outcome, exposure, observed_confounders, missing_confounders,
                  target_exposures=[0, 1], link_function_suite=suite)
```

With no classifier it is unpenalized logistic regression, the same fit as the
default. It matches the binomial likelihood only for classifiers that
minimize log loss; trees and forests can predict exactly 0 or 1, which the
logit link rejects.

### Folds from a scikit-learn splitter

`folds` in CV-TMLE-A and CV-TMLE-B also takes a scikit-learn splitter. For
example, `StratifiedKFold(5, shuffle=True, random_state=0)` stratifies on the
same exposure and missingness pattern as the default, and `GroupKFold(5)` with
`groups=cluster_ids` keeps each cluster in one fold. The standard errors still
treat rows as independent.

## File organization

The Python package lives in [`src/missing_tmle/`](src/missing_tmle/).

| Files | Contents |
|---|---|
| [`__init__.py`](src/missing_tmle/__init__.py) | Public imports for the estimators and package helpers. |
| [`tmle_a.py`](src/missing_tmle/tmle_a.py), [`tmle_b.py`](src/missing_tmle/tmle_b.py) | The in-sample TMLE-A and TMLE-B algorithms. |
| [`cv_tmle_a.py`](src/missing_tmle/cv_tmle_a.py), [`cv_tmle_b.py`](src/missing_tmle/cv_tmle_b.py), [`cross_fitting.py`](src/missing_tmle/cross_fitting.py) | The cross-fitted estimators and their shared fold fitting and targeting code. |
| [`probability_helpers.py`](src/missing_tmle/probability_helpers.py), [`model_dictionaries.py`](src/missing_tmle/model_dictionaries.py) | Probability model defaults, fitting, prediction, and targeting weights. |
| [`outcome_helpers.py`](src/missing_tmle/outcome_helpers.py), [`link_function_suites.py`](src/missing_tmle/link_function_suites.py), [`fractional.py`](src/missing_tmle/fractional.py) | Initial outcome fits, link functions, fluctuation solvers, and fractional-response regression. |
| [`influence_functions.py`](src/missing_tmle/influence_functions.py) | Influence functions, estimated standard errors, Wald intervals, and contrasts. |
| [`data_preparation.py`](src/missing_tmle/data_preparation.py) | Helpers for preparing the confounder arrays. |
| [`pyproject.toml`](pyproject.toml) | Package metadata and dependencies. |
| [`tests/`](tests/) | Unit and integration tests. |

## Tests

```bash
cd missing_tmle/tests && python -m unittest
```
