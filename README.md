# Causal effects with a missing exposure and missing confounders

This repository has two parts:

- **`missing_tmle/`**: `missing_tmle`, a Python package (Python 3.10 or
  later) that estimates E(Y^a) when the exposure A and some confounders can be
  missing. It implements the TMLE-A and TMLE-B estimators of Wen and McGee,
  "Estimating average causal effects with incomplete exposure and
  confounders" (Journal of Causal Inference; the paper is
  `10.1515_jci-2023-0083.pdf`), and cross-fitted versions of both.
- **`simulations/`**: a Python recreation of the paper's simulation study
  (Table 3), plus new studies that test the estimators with flexible probability models
  on richer data-generating processes.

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
are always observed; the exposure A (`exposure`) and the confounders L_M
(`missing_confounders`) may be missing (`np.nan`). The package provides:

- **TMLE-A** (`TMLEA`): for the paper's first two missingness structures,
  where A and L_M are observed together (MAR) or A and L_M have separate
  observation indicators.
- **TMLE-B** (`TMLEB`): for the third structure, where each L_M column has its
  own observation indicator. The order of the L_M columns you supply is the
  observation sequence: a value after a missing column is treated as missing.
- **CV-TMLE-A and CV-TMLE-B** (`CVTMLEA`, `CVTMLEB`): cross-fitted versions,
  where every nuisance model is fitted on the other folds. They are
  implemented similarly to the CV-TMLE of Zheng and van der Laan (2011), but
  for TMLE-A and TMLE-B. The paper mentions cross-fitting in one sentence.
- Standard errors and confidence intervals from the influence functions, and
  `contrast` for differences such as E(Y^1) - E(Y^0).
- scikit-learn models for the probability models (exposure, exposure_observed, confounder_observed) and for the
  outcome and backward regressions, with `FractionalClassifierRegressor` for
  the backward regressions' fractional responses.

[`missing_tmle/README.md`](missing_tmle/README.md) documents the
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

Each run writes `raw.csv`, summary tables (bias, SE, coverage, next to the
paper's values for Table 3) and heatmaps to a folder under
`simulations/results/`.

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
| `make paper-replication` | 1,000 datasets, no bootstrap; TMLE gets influence-function CIs |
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
