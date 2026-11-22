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

## TMLE-B comparison

The completed 1,000-replication run has zero R or Python failures and zero
Python warnings. The largest paired estimate difference is 2.87e-9. Python's
summary calculations also match the independent R analysis within 2.69e-13.

| Specification | Python bias x100 | R bias x100 | Python empirical SE x100 | R empirical SE x100 |
|---|---:|---:|---:|---:|
| Correct | 0.033084 | 0.033084 | 2.096145 | 2.096145 |
| Misspecified outcome | 0.013514 | 0.013514 | 2.102469 | 2.102469 |
| Misspecified exposure | 0.031390 | 0.031390 | 2.096130 | 2.096130 |

The correct-specification empirical SE rounds to 2.10 in this R/Python run,
whereas the paper prints 2.09. All other rounded bias/SE entries match. The
cause of that single paper-table discrepancy is not established; the paired
comparison validates agreement with the original scripts on these inputs.

The subsequent 100-dataset matched pilot has zero failures or warnings:

| Nuisance fits | Bias x100 | Empirical SE x100 | RMSE x100 | Monte Carlo SE of bias x100 |
|---|---:|---:|---:|---:|
| Original logistic models | -0.079595 | 2.053328 | 2.044586 | 0.205333 |
| Neural probabilities, original outcome models | -0.111297 | 1.927983 | 1.921545 | 0.192798 |
| Neural probabilities and outcomes | -0.659810 | 1.914807 | 2.016226 | 0.191481 |

The fully neural configuration has greater observed bias in this pilot.
Differences between configurations are evaluated on the same 100 datasets;
the full 1,000-dataset baseline above is a separate comparison.

The TMLE-B scripts use Scenario III from `MNAR3_monotone_simulation_tudy`.
They keep the same workflow: export the original R generator's datasets
once, evaluate the authors' R estimators and Python `TMLEB` on those saved
datasets, and complete the parametric comparison before running ML fits.
Results are stored separately in `results/tmle_b/`.

```powershell
& 'C:/Program Files/R/R-4.6.1/bin/Rscript.exe' --vanilla simulation_comparison/export_data_b.R 1000
& C:/Users/btmay/anaconda3/python.exe -B simulation_comparison/validate_data_b.py
& 'C:/Program Files/R/R-4.6.1/bin/Rscript.exe' --vanilla simulation_comparison/run_reference_b.R 1000
& C:/Users/btmay/anaconda3/python.exe -B simulation_comparison/run_comparison_b.py --replications 1000 --workers 3
# Run only after the original-model comparison succeeds:
& C:/Users/btmay/anaconda3/python.exe -B simulation_comparison/run_neural_comparison_b.py --replications 100
& C:/Users/btmay/anaconda3/python.exe -B simulation_comparison/plot_comparison_b.py
& C:/Users/btmay/anaconda3/python.exe -B simulation_comparison/plot_comparison_b.py
```

`export_data_b.R` preserves existing datasets and generates only missing
replications, using the original `datagen.R`, n=2,500, and original seeds.
Incomplete files from an interrupted export are preserved with an
`.incomplete` suffix and repaired with their original seeds. The validator
checks the header and 2,500 rows in every file and records SHA-256 hashes.
`run_reference_b.R` never generates or overwrites datasets. It reads those
files, evaluates the original estimator bodies with glm2 1.2.1, and resumes
any saved reference estimates. Its optional third argument selects one
specification; separate specifications can run as independent R processes.
Running it again with the default `all` combines their checkpoints.
R and Python fits may run concurrently on the saved inputs using Python's
`--fit-only` option; after R finishes,
`--reuse-python-estimates` produces the paired analysis without refitting.

The three parametric specifications match the original R scripts:

| Component | Specification |
|---|---|
| Exposure | `A ~ LO + LM1 + LM2 + LO:LM1` |
| Exposure observation | `RA ~ LO*LM1*LM2` |
| First confounder observation | `RL1 ~ LO` |
| Second confounder observation | `RL2 ~ LO + LM1 + LO:LM1`, among observed LM1 |
| Initial outcome | `Y ~ A + LO + LM1 + LM2 + LM1:LM2 + LM1:LO` |
| Backward T_1 | `T_2_updated ~ LO + LM1 + LO:LM1` |
| Backward T_0 | `T_1_updated ~ LO` |

The misspecified-outcome script changes only the initial outcome to
`Y ~ A + LO + I(LM1*LM2)`. The misspecified-exposure script changes only
the exposure model to `A ~ LO + LM2`; RA and RL models remain as above.
`paper_models_b.py` implements these feature transformations outside TMLEB.

The comparison reproduces the four quantities calculated by the original
`sim_analysis.R`: bias, empirical SE, bias divided by empirical SE, and
bias squared plus sample variance, each multiplied by 100. `r_analysis.csv`
calculates them in R; `summary.csv` calculates them independently in Python.
`paired_estimates.csv` and `agreement.json` record direct per-replication
agreement, errors, and targeting residuals. `metadata.json` records versions
and source hashes. `analysis_checks.json` verifies the R/Python summary
calculations, rounded paper benchmarks, and unchanged saved input files.
The paper's rounded bias/SE benchmarks are Table 3,
Scenario III, TMLE-B. Bootstrap coverage and HAL estimates are not reproduced.

The ML pilot uses the same first 100 saved Scenario III datasets and the
same neural settings used for TMLE-A: scaled 16-unit MLP classifiers for
pi_A, pi_RA, and each pi_RL. One configuration retains all authors' outcome
formulas; the second also uses the existing fractional-response neural
regressor for the initial and backward outcome fits. Both retain the
logit/expit link and numerical targeting. Results in `neural_100/` include
the matched 100-dataset parametric baseline, fit failures, warnings, Monte
Carlo SE of bias, and timing. These are un-cross-fitted pilot fits, not
bootstrap inference or evidence that a neural model is uniformly better.

## Runtime profiling and Python simulation data

New simulation work that does not reproduce the original R study uses
`python_datagen.generate_tmle_data`. Original-paper comparisons continue to
read the saved R-generated datasets.

`profile_runtime.py` measures complete Python TMLE-A and TMLE-B calls on
common Python-generated data. It compares default logistic nuisance fits,
neural probability fits with logistic outcomes, and neural probability and
outcome fits. Separate experiments vary the number of L_M columns, exposure
levels, and L_O columns. Every exposure level is targeted. Native thread
pools are limited to one thread and timing fits run serially. Profiling is
performed separately from the repeated timings.

```powershell
& C:/Users/btmay/anaconda3/python.exe -B simulation_comparison/profile_runtime.py
& C:/Users/btmay/anaconda3/python.exe -B simulation_comparison/render_runtime_report.py
```

The default run uses n=2,500 and five unprofiled repetitions at each
setting, with a warmup fit per algorithm/configuration. Outputs are under
`results/runtime_benchmark/`: raw timings, medians and interquartile ranges,
six interactive flamegraphs, folded stacks, standard cProfile files,
figures, and environment/source metadata. The new [runtime report](RUNTIME_REPORT.md)
documents the dimension settings and measurement scope. Command-line
arguments can change the grids, sample size, repetition count, and output
directory; `--skip-profiles` runs timing only.
