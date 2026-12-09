# Causal effects with a missing exposure and missing confounders

This repository has two parts:

- **`python_package/`**: `missing_tmle`, a Python package (Python 3.10 or
  later) that estimates E(Y^a) when the exposure A and some confounders can be
  missing. It implements the TMLE-A and TMLE-B estimators of Wen and McGee,
  "Estimating average causal effects with incomplete exposure and
  confounders" (Journal of Causal Inference; the paper is
  `10.1515_jci-2023-0083.pdf`), and cross-fitted versions of both.
- **`simulations/`**: a Python recreation of the paper's simulation study
  (Table 3), plus new studies that test the estimators with flexible pi models
  on richer data-generating processes.

## The package

```bash
pip install -e python_package
```

```python
from missing_tmle import TMLEA
estimates = TMLEA(Y, A, L_O, L_M, a=[0, 1])
```

Y and the confounders L_O are always observed; A and the confounders L_M may
be missing (`np.nan`). The package provides:

- **TMLE-A** (`TMLEA`): for the paper's first two missingness structures,
  where A and L_M are observed together (MAR) or A and L_M have separate
  observation indicators.
- **TMLE-B** (`TMLEB`): for the third structure, where each L_M column has its
  own observation indicator. The order of the L_M columns you supply is the
  observation sequence: a value after a missing column is treated as missing.
- **CV-TMLE-A and CV-TMLE-B** (`CVTMLEA`, `CVTMLEB`): cross-fitted versions,
  where every nuisance model is fitted on the other folds. The paper mentions
  cross-fitting in one sentence; these implementations are our own extension.
- Standard errors and confidence intervals from the influence functions, and
  `contrast` for differences such as E(Y^1) - E(Y^0).
- scikit-learn models for the pi models (pi_A, pi_RA, pi_RL) and for the
  outcome and backward regressions, with `FractionalClassifierRegressor` for
  the backward regressions' fractional responses.

[`python_package/README.md`](python_package/README.md) documents the
interface: the requirements on each model, which columns and rows each
nuisance model receives, cross-fitting folds, and how to run the package's
tests. [`examples/`](examples/README.md) shows neural-network nuisance models.

## The simulations

[`simulations/README.md`](simulations/README.md) describes the
data-generating processes, methods and learners in full. The studies are:

- **Table 3 replication.** E(Y^1) at n = 2,500 in Scenarios I, II and III
  (one per missingness structure), under the correct, misspecified-outcome and
  misspecified-exposure specifications. It compares complete-case analysis
  and multiple imputation (m = 50), each followed by complete-data TMLE-A,
  with ICE, IPW, and TMLE-A (Scenarios I and II) or TMLE-B (Scenario III). At
  the paper's scale there are 1,000 datasets per scenario and 1,000 bootstrap
  resamples per dataset. Our MI follows the paper's description;
  `simulations/README.md` lists how it differs from the authors' code.
- **Comparison with the authors' code.**
  [`simulations/compare_to_original/`](simulations/compare_to_original/README.md)
  holds the authors' released R scripts, unchanged, and checks that the
  package's TMLE-A and TMLE-B estimates agree with theirs dataset by dataset.
- **D1-D4 families.** Four data-generating processes with a continuous
  confounder and linear or nonlinear exposure and outcome models, in each of
  the three missingness structures, with dials for positivity, missingness
  rate, sample size and (in the second and third structures) missingness
  shape. They run TMLE-A/TMLE-B with in-sample pi models; separate studies add
  CV-TMLE-A/CV-TMLE-B.
- **Many covariates.** Ten covariates with A and L_M missing together,
  comparing TMLE-A with CV-TMLE-A: at n = 100, where flexible pi models have
  room to overfit; with heavy-tailed covariates at n = 100 and 500; and at
  n = 5,000 and 10,000 with smooth higher-order interactions, where a
  calibrated MLP is added as a learner and HAL is left out. These studies are
  defined in `simulations/config.py` and `simulations/dgp/many_covariates.py`.
- **Learners.** The pi models come from `logistic_main` (main-effects logistic
  regression), `spline`, `spline_int2` and `spline_int3` (penalized spline
  logistic regression with up to three-way interactions) and `hal` (highly
  adaptive lasso, in the simulations only, not in the package).

Each run writes `raw.csv`, summary tables (bias, SE, coverage, next to the
paper's values for Table 3) and heatmaps to a folder under
`simulations/results/`.

## Make commands

Run these from the repository root. `make help` lists the targets and
variables. `JOBS=` sets the number of parallel workers (default: the number
of CPU cores), and `RESULTS=` the output folder, relative to `simulations/`
(default `results`). Rerunning an interrupted command with the same settings
skips the datasets already done. Dataset counts are per scenario and sample
size.

| Command | What it does |
|---|---|
| `make install` | install the simulations' Python dependencies |
| `make test` | simulation unit tests (about 15 seconds) |
| `make smoke` | 4 datasets x 10 bootstraps for `STUDY`: checks the pipeline end to end |
| `make table3` | 1,000 datasets, no bootstrap, for each study in `STUDIES` (default `table3`); TMLE gets influence-function CIs |
| `make table3-boot` | the paper's scale, 1,000 datasets x 1,000 bootstraps, for each study in `STUDIES` (days on a laptop, because of MI) |
| `make table3-boot-small` | 100 datasets x 100 bootstraps for each study in `STUDIES` |
| `make table3-no-mi` | Table 3 without MI, 1,000 datasets, no bootstrap |
| `make table3-no-mi-boot` | Table 3 without MI at the paper's scale, 1,000 x 1,000 (about 6 hours) |
| `make table3-no-mi-boot-small` | Table 3 without MI, 100 x 100 (a few minutes) |
| `make families` | the D1-D4 family studies in `FAMILY_STUDIES`: 500 datasets, no bootstrap |
| `make families-boot` | the families study, TMLE-A/TMLE-B, 100 x 100 |
| `make families-cv-boot` | the families study, TMLE-A/TMLE-B and CV-TMLE-A/CV-TMLE-B, 100 x 100 |
| `make families-cv-only-boot` | the families study, CV-TMLE-A/CV-TMLE-B only, 100 x 100 |
| `make many-covariates` | ten covariates at n = 100: 500 datasets, no bootstrap |
| `make many-covariates-t5` | heavy-tailed covariates at n = 100 and 500: 500 datasets, no bootstrap |
| `make many-covariates-large-n` | ten covariates at n = 5,000 and 10,000: 250 datasets, no bootstrap |
| `make tmle-learner` | TMLE-A/TMLE-B on `STUDY` with the pi models from `LEARNER`: 100 datasets, no bootstrap, influence-function CIs. `LEARNER` applies to studies without their own learner list, such as `table3` |
| `make compare-original` | the package against the authors' R code on their datasets (needs R and the authors' R packages) |
| `make summarize` | rebuild tables and heatmaps for every run folder in `RESULTS` |
| `make clean-results` | delete smoke-test results |

For example, `make table3 STUDIES=table3_no_mi JOBS=8` or
`make tmle-learner STUDY=table3 LEARNER=spline`.

## AI use statement

AI was used extensively throughout the project, especially for writing code. I used both Claude and GPT-Sol and both codex and claude code. Claude in particular was used quite often, more than in previous projects.
