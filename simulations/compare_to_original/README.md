# Compare the package with the authors' original R code

Checks that the package's TMLE-A / TMLE-B give the same estimate as the
authors' released R scripts on **their own simulated datasets** (same
`datagen.R`, same seeds), dataset by dataset.

```
make compare-original PY=../.venv/bin/python     # from the repository root
```

or step by step, from this folder:

```
Rscript export_R.R data 1000        # their datasets (base R only)
Rscript export_R.R estimates 1000   # their per-dataset estimates (needs their R packages)
python run_package.py --reps 1000   # the package on the same datasets, same formulas
python compare.py                   # results/compare_summary.md
```

## Contents

- `original_R/`: the authors' simulation code, copied unchanged from commit
  `fc72d02` ("Simulation study codes for replication").
- `export_R.R`: writes `data/scenario_{I,II,III}.csv` with their `datagen.R`
  and their seed sequence (`set.seed(112789)`, `seeds = floor(runif(1000)*10^8)`,
  `set.seed(seeds[m])`, `datagen(2500)`), and `results/R_estimates.csv` by
  evaluating each script's own `myfunc(m)` definition unchanged (called with
  `parallel::mclapply` instead of their `doParallel`/`foreach` cluster).
- `run_package.py`: the package's TMLE on those datasets with the scripts' glm
  formulas (see `their_models`), including the Scenario III preprocessing
  (`LM2 = NA` where `LM1` is missing).
- `compare.py`: max/mean |R - package|, correlation, bias and empirical SE per
  scenario x spec; lists every dataset with |diff| > 1e-4.

## Which R folder is which paper scenario

Checked from each folder's `datagen.R` against Section 5 of the paper:

| Paper | Folder | Missingness |
|---|---|---|
| Scenario I (MAR) | `MAR_simulation_study` | one R for A and L_M, depends on L_O |
| Scenario II (I_A) | `MNAR2_simulation_study` | separate R_A and joint R_L; R_A depends on A and L_M |
| Scenario III (I_B) | `MNAR3_monotone_simulation_tudy` | separate R_A, R_L1, R_L2; R_L2 depends on L_M1 |
| not in Table 3 | `MNAR1_simulation_study` | one R for A and L_M, depends on an unmeasured U2 |

Specifications map to scripts as: correct = `tmle.R`, misspecified outcome =
`*isspecify/tmle_mis_out.R`, misspecified exposure = `*isspecify/tmle_mis_ipw.R`.
In Scenario II the misspecified-exposure script also misspecifies pi_RA
(`RA ~ LO + LM2`).

Their R estimator scripts load geepack, ResourceSelection, ltmle,
SuperLearner, lme4, glm2, mice, data.table, doParallel and foreach.
