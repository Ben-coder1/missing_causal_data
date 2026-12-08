# missing_tmle

TMLE-A and TMLE-B, and their cross-fitted versions CV-TMLE-A and CV-TMLE-B, for
E(Y^a) when the exposure A and some confounders (L_M) can be missing.

```bash
pip install -e python_package
```

```python
from missing_tmle import TMLEA, TMLEB, CVTMLEA, CVTMLEB, contrast

estimates = TMLEA(Y, A, L_O, L_M, a=[0, 1])
result = CVTMLEB(Y, A, L_O, L_M, a=[0, 1], folds=5, random_state=0,
                 return_inference=True)
difference = contrast(result, [-1, 1])      # E(Y^1) - E(Y^0)
```

Y and L_O are fully observed; missing A and L_M entries are `np.nan`.
`split_confounders` splits a table of confounders into L_O and L_M.

## Using scikit-learn models

**Pi models** (`estimators={'pi_A': ..., 'pi_RA': ..., 'pi_RL': ...}`): any
classifier with `fit`, `predict_proba` and `classes_`, including Pipelines,
`GridSearchCV`, `StackingClassifier` and `CalibratedClassifierCV`. Each model is
cloned before every fit, so one object can be reused. Probabilities are not
clipped; a predicted probability of exactly 0 stops the fit.

**Outcome and backward regressions** (`link_function_suite` entries
`regression`, `estimate_eta_1`, `estimate_eta_0`): any object with `fit` and a
`predict` that returns means (not labels or link values), or a fitting
function. The backward regressions get fractional responses in [0, 1], and with
the default logit link their predictions must lie strictly inside (0, 1).

### What each model receives

Each model gets a NumPy array whose columns are in this order. L_O has p
columns and L_M has q columns, in the order you supply them (for TMLE-B that
order is the observation sequence).

| Model | Columns of X | Rows it is fitted on |
|---|---|---|
| pi_A | L_O, L_M | complete cases (A and all of L_M observed) |
| pi_RA | L_O, L_M | rows with all of L_M observed |
| pi_RL, TMLE-A | L_O | all rows |
| pi_RL stage k, TMLE-B | L_O, L_M[:, :k-1] | rows with the first k-1 L_M columns observed |
| eta_1 (outcome) | 1, A, L_O, L_M | complete cases |
| eta_0 (backward), TMLE-A | 1, L_O | rows with all of L_M observed |
| backward stage k-1, TMLE-B | 1, L_O, L_M[:, :k-1] | rows with the first k L_M columns observed |

The outcome and backward regressions get a constant column of ones first.
scikit-learn models fit their own intercept, so the column is harmless, but
you can drop it with `ColumnTransformer([('intercept', 'drop', [0])],
remainder='passthrough')`. CV-TMLE-B's `lookback` shortens the L_M columns a
stage uses; see its docstring. In CV-TMLE-A and CV-TMLE-B every model is fitted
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

pi_RL stage k sees fewer columns than pi_A (see the table above), so a
pipeline that picks columns by position, like the next example, suits only
the models whose columns it names.

### Example: different features for different columns

Columns are chosen by position. Here pi_A and pi_RA use splines for the
continuous columns of L = [L_O, L_M] and pass the binary ones through:

```python
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

continuous, binary = [0, 1, 3], [2]          # positions in [L_O, L_M]
spline_logistic = make_pipeline(
    ColumnTransformer([('spline', SplineTransformer(n_knots=5), continuous),
                       ('binary', 'passthrough', binary)]),
    LogisticRegression(C=1.0, max_iter=1000),
)
estimates = TMLEA(Y, A, L_O, L_M, a=[0, 1],
                  estimators={'pi_A': spline_logistic, 'pi_RA': spline_logistic})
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
estimates = TMLEB(Y, A, L_O, L_M, a=[0, 1], link_function_suite=suite)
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
cd python_package/tests && python -m unittest
```
