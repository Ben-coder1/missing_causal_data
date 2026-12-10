# missing_tmle

TMLE-A and TMLE-B, and their cross-fitted versions CV-TMLE-A and CV-TMLE-B, for
E(Y^a) when the exposure A and some confounders (L_M) can be missing.

```bash
pip install -e missing_tmle
```

```python
from missing_tmle import TMLEA, TMLEB, CVTMLEA, CVTMLEB, contrast

estimates = TMLEA(outcome, exposure, observed_confounders, missing_confounders,
                  target_exposures=[0, 1])
result = CVTMLEB(outcome, exposure, observed_confounders, missing_confounders,
                 target_exposures=[0, 1], folds=5, random_state=0, return_inference=True)
difference = contrast(result, [-1, 1])      # E(Y^1) - E(Y^0)
```

`outcome` (Y) and `observed_confounders` (L_O) are fully observed; missing
`exposure` (A) and `missing_confounders` (L_M) entries are `np.nan`.
`split_confounders` splits a table of confounders into the two confounder arrays.

## Using scikit-learn models

**Probability models** (`estimators={'exposure': ..., 'exposure_observed': ...,
'confounder_observed': ...}`): any
classifier with `fit`, `predict_proba` and `classes_`, including Pipelines,
`GridSearchCV`, `StackingClassifier` and `CalibratedClassifierCV`. Each model is
cloned before every fit, so one object can be reused. Probabilities are not
clipped; a predicted probability of exactly 0 stops the fit.

**Outcome and backward regressions** (`estimators` keys `outcome` and `backward`,
or `link_function_suite` entries `regression`, `estimate_outcome_model`,
`estimate_backward_model`): any object with `fit` and a
`predict` that returns means (not labels or link values), or a fitting
function. The backward regressions get fractional responses in [0, 1], and with
the default logit link their predictions must lie strictly inside (0, 1).

### What each model receives

Each model gets a NumPy array whose columns are in this order.
`observed_confounders` has n_observed_confounders columns and
`missing_confounders` has n_missing_confounders columns, in the order you
supply them (for TMLE-B that order is the observation sequence).

| Model (`estimators` key) | Columns of X | Rows it is fitted on |
|---|---|---|
| exposure | observed_confounders, missing_confounders | complete cases (exposure and every missing_confounders column observed) |
| exposure_observed | observed_confounders, missing_confounders | rows with every missing_confounders column observed |
| confounder_observed, TMLE-A | observed_confounders | all rows |
| confounder_observed stage k, TMLE-B | observed_confounders, missing_confounders[:, :k-1] | rows with the first k-1 missing_confounders columns observed |
| outcome | 1, exposure, observed_confounders, missing_confounders | complete cases |
| backward, TMLE-A | 1, observed_confounders | rows with every missing_confounders column observed |
| backward stage k-1, TMLE-B | 1, observed_confounders, missing_confounders[:, :k-1] | rows with the first k missing_confounders columns observed |

The outcome and backward regressions get a constant column of ones first.
scikit-learn models fit their own intercept, so the column is harmless, but
you can drop it with `ColumnTransformer([('intercept', 'drop', [0])],
remainder='passthrough')`. CV-TMLE-B's `lookback` shortens the missing_confounders
columns a stage uses; see its docstring. In CV-TMLE-A and CV-TMLE-B every model is fitted
on the rows above within each training fold.

The package passes raw columns only: it adds no interactions, splines or
other transformations. To fit a different model, put the feature steps and the
classifier in a scikit-learn `Pipeline` and pass the pipeline. For example, a
logistic model with all two-way interactions:

```python
from sklearn.preprocessing import PolynomialFeatures

interactions_logistic = make_pipeline(
    PolynomialFeatures(degree=2, interaction_only=True, include_bias=False),
    LogisticRegression(penalty=None, max_iter=1000),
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

## Tests

```bash
cd missing_tmle/tests && python -m unittest
```
