# Causal effects with a missing exposure and missing confounders

The repository has two main parts and a small set of examples.

- **`missing_tmle/`** is a Python package (Python 3.10 or later) for
  estimating E(Y^a), the expected outcome if everyone received the target
  exposure level a. It handles missing exposures and confounders under the
  paper's assumptions, including settings where data are missing not at random.
  It implements the TMLE-A and TMLE-B estimators of Wen and McGee,
  "Estimating average causal effects with incomplete exposure and
  confounders" (Journal of Causal Inference), and cross-fitted versions of both.
  It supports a range of nuisance learners, including scikit-learn models.
- **`simulations/`** recreates the paper's Table 3 simulation study in
  Python and adds studies with different learners, data-generating processes,
  and combinations of model misspecification.
- **`examples/`** contains worked examples of custom nuisance learners,
  including scikit-learn pipelines and neural-network models.

## The package

```bash
pip install -e missing_tmle
```

```python
from missing_tmle import TMLEA
estimates = TMLEA(outcome, exposure, observed_confounders, missing_confounders,
                  target_exposures=[0, 1])
```

The outcome Y (`outcome`) and the confounders L_O (`observed_confounders`)
are always observed. Use `np.nan` for missing values in the exposure A
(`exposure`) and the confounders L_M (`missing_confounders`).

- **TMLE-A** (`TMLEA`) is a TMLE designed for missing exposures and
  covariates. It treats the potentially missing covariates as one group.
- **TMLE-B** (`TMLEB`) extends TMLE-A by giving each potentially missing
  covariate its own observation indicator. Observation at each step can depend
  on the always-observed confounders and earlier covariate values. Supply the
  columns in observation order. After the first missing value in a row,
  later values are treated as missing.
- **CV-TMLE-A and CV-TMLE-B** (`CVTMLEA`, `CVTMLEB`) are the cross-fitted
  versions of TMLE-A and TMLE-B.
- Standard errors and confidence intervals from the influence functions, and
  `contrast` for differences such as E(Y^1) - E(Y^0).
- Use scikit-learn learners or supply custom estimators for the exposure and
  observation probabilities, outcome model, and backward regressions.
  `FractionalClassifierRegressor` adapts compatible classifiers for the
  backward regressions' fractional responses.

Run `make test-package` from the repository root to run the package tests.
The [package README](missing_tmle/README.md) documents the model interfaces,
the columns and rows each nuisance model receives, and the cross-fitting
options. The [examples](examples/README.md) show how to supply custom learners.

## The simulations

### Set up the simulation environment

Create and activate a virtual environment from the repository root, then use
`make install` to install the pinned simulation dependencies. The pins were
checked with Python 3.13.

On macOS, Linux, or Windows with WSL:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
make install PY=python
```

To create and activate a native Windows Python environment in PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

The Make simulation targets use Unix shell commands. On Windows, run them
from WSL with the Bash setup above.

### Run a study

- **Full Table 3 replication.** `make paper-replication-boot` runs 1,000
  datasets per scenario with 1,000 bootstrap resamples per dataset. This can
  take days on a laptop, largely because of multiple imputation.
- **Quick Table 3 replication.** `make paper-replication` skips the
  bootstrap and uses influence-function confidence intervals for TMLE.
  It took 22 minutes on 10 cores.
- **All no-bootstrap studies.** `make all` runs the Table 3 replication,
  the D1-D4 family studies, and the ten-covariate studies, then generates
  summary tables, coverage heatmaps, and violin plots.
- **Quick route to the ten-covariate violin plots.** Run `make many-covariates-large-n`
  followed by `make visualize` to generate the
  [TMLE-A](simulations/results/many_covariates/many_covariates_large_n_r250_b0/violins_by_n_main_effects_TMLE.png)
  and [CV-TMLE-A](simulations/results/many_covariates/many_covariates_large_n_r250_b0/violins_by_n_main_effects_CVTMLE.png)
  violin plots with a main-effects outcome model. This no-bootstrap run uses
  250 datasets per scenario at each of n = 5,000 and 10,000. Its runtime
  depends on the hardware and number of workers.

See the [simulation README](simulations/README.md) for details on the
data-generating processes, methods, and learners. The studies include:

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
  shape. They run TMLE-A/TMLE-B with in-sample probability models; separate studies add
  CV-TMLE-A/CV-TMLE-B.
- **Many covariates.** Ten covariates with A and L_M missing together,
  comparing TMLE-A with CV-TMLE-A: at n = 100, where flexible probability models have
  room to overfit; with heavy-tailed covariates at n = 100 and 500; and at
  n = 5,000 and 10,000 with smooth higher-order interactions, where a
  calibrated MLP is added as a learner. These studies are
  defined in `simulations/config.py` and `simulations/dgp/many_covariates.py`.
- **Learners.** The probability models come from `logistic_main` (main-effects logistic
  regression), `spline`, `spline_int2` and `spline_int3` (penalized spline
  logistic regression with up to three-way interactions).

Each run writes `raw.csv` under `simulations/results/`. Run `make summarize`
to create coverage heatmaps and tables of bias, standard error, and coverage.
The replication table includes the paper's values for comparison. Run
`make visualize` to create violin plots of the estimates across simulated datasets.

## Make commands

Run these from the repository root. `JOBS=` sets the number of parallel
workers (default: the number of CPU cores). Dataset counts are per scenario
and sample size, and results go to `simulations/results/<group>/<study>_<scale>/`, with the groups
`paper_replication/`, `families/` and `many_covariates/`. A study run at several sample sizes
keeps them in one folder.

Like a build, make only reruns what is out of date. A finished step leaves an
empty `.<step>_complete` file in the repository root. A change to the
simulation or package code reruns a finished study from scratch; a study
that was interrupted (no `_complete` file yet) resumes from its `raw.csv`,
unless its settings or code changed since; then it starts over. A step
whose `_complete` file is missing (after `make clean`, say) but whose folder
holds a finished run redoes it from scratch.
Any run makes `summarize` and `visualize` out of date, and a change to
`summarize.py` or `visualize.py` redoes only those. `make clean` deletes the
`_complete` files (results are kept); `make full_clean` also deletes every
run folder in `simulations/results`, raw.csv included, which git cannot restore.

| Command | What it does |
|---|---|
| `make all` | every no-bootstrap study (paper replication, families, ten covariates), then `summarize` and `visualize` |
| `make install` | install the simulations' Python dependencies |
| `make test` | simulation unit tests (about 15 seconds) |
| `make test-package` | the package's own tests, with pytest; the slow Monte Carlo tests are skipped |
| `make test-package-slow` | every package test, including the slow Monte Carlo ones (`RUN_SLOW=1`) |
| `make smoke` | 4 datasets x 10 bootstraps for `STUDY`: checks the pipeline end to end (always runs) |
| `make paper-replication` | 1,000 datasets, no bootstrap, influence-function CIs for TMLE |
| `make paper-replication-boot` | the paper's scale, 1,000 datasets x 1,000 bootstraps (days on a laptop, because of MI) |
| `make paper-replication-boot-small` | 100 datasets x 100 bootstraps |
| `make paper-replication-no-mi` | the replication without MI, 1,000 datasets, no bootstrap |
| `make paper-replication-no-mi-boot` | the replication without MI at the paper's scale, 1,000 x 1,000 (about 6 hours) |
| `make paper-replication-no-mi-boot-small` | the replication without MI, 100 x 100 (a few minutes) |
| `make families` | the D1-D4 family studies (TMLE and CV-TMLE, positivity, missingness, n, missingness shape): 500 datasets, no bootstrap |
| `make families-boot` | the families study, TMLE-A/TMLE-B, 100 x 100 |
| `make families-cv-boot` | the families study, TMLE-A/TMLE-B and CV-TMLE-A/CV-TMLE-B, 100 x 100 |
| `make families-cv-only-boot` | the families study, CV-TMLE-A/CV-TMLE-B only, 100 x 100 |
| `make many-covariates` | ten covariates at n = 100: 500 datasets, no bootstrap |
| `make many-covariates-t5` | heavy-tailed covariates at n = 100 and 500: 500 datasets, no bootstrap |
| `make many-covariates-large-n` | ten covariates at n = 5,000 and 10,000: 250 datasets, no bootstrap |
| `make summarize` | tables and heatmaps for every run folder |
| `make visualize` | violin plots for every run folder |
| `make tmle-learner` | TMLE-A/TMLE-B on `STUDY` with the probability models from `LEARNER`: 100 datasets, no bootstrap, influence-function CIs (always runs). `LEARNER` applies to studies without their own learner list, such as `paper_replication` |
| `make compare-original` | the package against the authors' R code on their datasets (needs R and the authors' R packages) |
| `make clean` | forget which steps are finished (results are kept) |
| `make clean-smoke` | delete smoke-test results |
| `make full_clean` | `make clean`, then delete everything in `simulations/results` (raw.csv files are not in git, so they are gone for good) |

For example, `make families JOBS=8` or
`make tmle-learner STUDY=paper_replication LEARNER=spline`.

## AI use statement

AI was used extensively throughout the project, especially for writing code. I used both Claude and GPT-Sol and both codex and claude code. Claude in particular was used quite often, more than in previous projects.
