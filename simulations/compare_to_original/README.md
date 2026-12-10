# Compare the package with the authors' original R code

Checks that the package's TMLE-A / TMLE-B give the same estimate as the
authors' released R scripts on **their own simulated datasets** (same
`datagen.R`, same seeds), dataset by dataset.

The comparison uses R to generate the datasets and run the authors' estimators.
Install R, make sure `Rscript` is on your `PATH`, and install the R packages
loaded by the [original scripts](original_R/).

After running `make install`, run this command from the repository root. See
the [root README](../../README.md) for virtual environment setup and other Make
commands.

```bash
make compare-original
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

