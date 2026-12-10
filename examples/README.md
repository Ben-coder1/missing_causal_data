# Neural nuisance-model examples

The data-generating settings, nuisance models, and tuning parameters in these
examples were chosen solely to demonstrate package functionality. The scripts
show how to call the four estimators in `missing_tmle` and supply your own
nuisance models, including scikit-learn estimators and pipelines, through the
`estimators` argument. For statistical studies, see the
[simulations folder](../simulations/README.md).

## Run the examples

From the repository root, activate your Python environment and install the
package once. Then run any of the four scripts in that same environment.

```sh
python -m pip install -e ./missing_tmle

python examples/neural_nuisance_models_tmle_a.py
python examples/neural_nuisance_models_tmle_b.py
python examples/neural_nuisance_models_cv_tmle_a.py
python examples/neural_nuisance_models_cv_tmle_b.py
```

On Windows, if `python` opens the Microsoft Store, use the Python executable
from your environment directly. For a virtual environment named `.venv`, replace
`python` with `.\.venv\Scripts\python.exe` in the commands above.

## What the two runs compare

Each script fits the estimator named in its filename twice on one simulated
dataset. Both runs use the same neural classifier choices for the exposure and
observation probability models. They differ in how they fit the outcome and
backward regressions.

| Terminal output | Outcome and backward regressions |
|---|---|
| `Neural pi / logistic outcomes` | The package's default logistic regressions |
| `Neural pi / neural outcomes` | Neural regressions supplied through the `outcome` and `backward` keys in `estimators` |

The neural run uses `FractionalClassifierRegressor` to let an `MLPClassifier`
fit the fractional responses in the backward regression.

Each run prints three estimated outcome rates, for assigning everyone exposure
level 2, 0, or 1, in that order. Each CV run uses five folds for cross-fitting.

Each script has a `generate_data()` function that simulates 2,000 rows with a
binary outcome, a three-level exposure, and two fully observed covariates.
The A examples generate one partially observed confounder. The B examples
generate two so they can demonstrate sequential observation models. The A
scripts use the same data as each other, as do the B scripts. In each script,
the `# missing_tmle package call` comment in `main()` marks the estimator call.
