# TMLE-A simulation comparison

This directory compares the existing Python `TMLEA` function against the
authors' MNAR2 scripts (the paper's Scenario II / TMLE-A). The package
implementation is unchanged. `paper_models.py` supplies regression choices
with the authors' feature formulas through the existing estimator dictionary
and link-function suite.

## Completed comparison

Using glm2 1.2.1 and 1,000 replications per specification (n=2,500):

| Specification | Python bias x100 | R bias x100 | Python empirical SE x100 | R empirical SE x100 |
|---|---:|---:|---:|---:|
| Correct | 0.056853 | 0.056853 | 1.869146 | 1.869146 |
| Misspecified outcome | 0.039079 | 0.039079 | 1.871418 | 1.871418 |
| Misspecified probabilities | 0.055234 | 0.055234 | 1.844539 | 1.844539 |

All specifications reproduce the paper's Table 3 rounded bias/SE values.
There were zero failed Python fits. The largest absolute paired discrepancy
across all 3,000 estimates was 4.35e-9. This establishes numerical agreement
for these simulation configurations, not validation of inference or all inputs.
The full Python cache predates the numerical solver's Y-to-k interface refactor;
`results/refactor_check.json` records a subsequent 12-fit equivalence check.
The separate glm2 rerun's 1,000 uncompressed datasets were also checked against
the original saved data. See `results/summary.csv` and `results/agreement.json`.

## Reproduce

From the repository root, using R and Python with NumPy, pandas, SciPy,
scikit-learn, and statsmodels installed:

```powershell
& 'C:/Program Files/R/R-4.6.1/bin/Rscript.exe' --vanilla simulation_comparison/generate_reference.R 1000
& C:/Users/btmay/anaconda3/python.exe simulation_comparison/run_comparison.py --replications 1000
```

If needed, install `glm2` into the local, ignored dependency directory:

```powershell
New-Item -ItemType Directory -Force simulation_comparison/r_library
& 'C:/Program Files/R/R-4.6.1/bin/Rscript.exe' --vanilla -e "install.packages('glm2', lib='simulation_comparison/r_library', repos='https://cloud.r-project.org', type='source')"
```

The R script sources the original `MNAR2_simulation_study/datagen.R`, uses
the original 1,000-replication seed list, and generates n=2,500 subjects per
replication. It evaluates the original estimator function bodies, removing
unrelated package loading and parallel-cluster setup. It requires the original
`glm2` backend (either installed normally or under `simulation_comparison/r_library`).
Base R `glm` is not a suitable numerical substitute here: preliminary runs
produced boundary estimates and substantially different simulation summaries.
The actual backend is recorded in `results/r_backend.txt`.

Three specifications are included:

| Model | Correct specification | Misspecification |
|---|---|---|
| Exposure | `A ~ LO + LM1 + LM2 + LO:LM1` | `A ~ LO + LM2` |
| Exposure observation | `RA ~ LO*LM1*LM2` | `RA ~ LO + LM2` |
| Confounder observation | `RL ~ LO` | Unchanged |
| Initial outcome | `Y ~ A + LO + LM1 + LM2 + LM1:LM2 + LM1:LO` | `Y ~ A + LO + I(LM1*LM2)` |
| Second outcome | `T_1_updated ~ LO` | Unchanged |

The misspecified-outcome scenario changes only the initial outcome model;
the misspecified-probabilities scenario changes the first two probability
models. These match the corresponding scripts in `MNAR2_simulation_study/misspecify`.
The data generators in the two directories are identical. All three scenarios
use the same seeds, so the saved datasets can be shared across specifications.

Python calls the existing function as follows (see `configure_models`):

```python
TMLEA(
    Y=data.Y.to_numpy(),
    A=data.A.to_numpy(),
    L_O=data[['LO']].to_numpy(),
    L_M=data[['LM1', 'LM2']].to_numpy(),
    a=np.array([1]),
    estimators=choices,
    link_function_suite=suite,
)
```

## Outputs and interpretation

- `results/data/`: compressed copies of the R-generated data.
- `results/r_estimates.csv`: the R reference estimates for all specifications.
- `results/paired_estimates.csv`: paired Python/R estimates and fit errors.
- `results/python_estimates.csv`: reusable Python estimates. To run Python
  while the R reference is running, use `--fit-only`; once R finishes,
  use `--reuse-python-estimates` to produce the paired summaries.
- `results/summary.csv`: bias, empirical SE, RMSE, Monte Carlo SE of bias,
  and the authors' MSE convention (bias squared plus sample variance).
- `results/agreement.json`: maximum/mean absolute paired differences and failures.
- `results/metadata.json`: versions, sample size, truth, target, and R backend.

Bias uses the original `sim_analysis.R` truth, 0.2875733. Empirical SE is the
sample standard deviation of replicate estimates, not an individual fit's SE.
The paper comparison columns refer to Table 3, Scenario II, TMLE-A, with bias
and SE multiplied by 100. The paper values are rounded; the paired R comparison
is the more direct check of implementation equivalence. The MSE convention in
the authors' analysis differs slightly from averaging squared errors because
it uses sample variance with denominator B-1 rather than B.

This comparison does **not** evaluate bootstrap confidence-interval coverage,
HAL fits, other missingness scenarios, or general multiclass performance.
It validates the binary simulation special case using the multivalued API.
Failed Python fits are recorded, counted, and cause a nonzero exit status.
