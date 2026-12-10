# Simulation study (Python)

A Python recreation of the simulation study in Wen and McGee, "Estimating
average causal effects with incomplete exposure and confounders" (JCI,
2023), built on the TMLE-A and TMLE-B implementations in
`../missing_tmle`. On top of the replication it adds machine-learning
learners for the exposure and missingness models (the probability models).

The package is used as is. Everything in this folder calls it from outside.

## Quick start

Run `make` from the repository root (the Makefile lives there):

```bash
make install                       # numpy, scipy, scikit-learn, statsmodels, pandas, matplotlib, tqdm
make test                          # unit tests
make smoke                         # 4 datasets x 10 bootstraps: checks the whole pipeline in about a minute
make paper-replication             # 1,000 datasets, no bootstrap (TMLE gets EIF-based CIs)
make paper-replication-boot        # the paper's scale: 1,000 datasets x 1,000 bootstraps
make paper-replication-boot-small  # 100 datasets x 100 bootstraps
make tmle-learner                  # TMLE with ML probability models (LEARNER=), 100 datasets, EIF-based CIs
make compare-original              # the package vs the authors' R code on their own datasets (needs R)
make all                           # every no-bootstrap study, then tables and violin plots
```

Set `JOBS=` to control parallel workers (default: all cores). The
`paper-replication-no-mi*` targets run the replication without MI, which
takes most of the run time (50 imputations per fit). Runs write to `results/<group>/<study>_<scale>/` (groups: `paper_replication/`, `families/`,
`many_covariates/`); a study run at several sample sizes keeps them all in one folder.
Make reruns only what is out of date (see the root README): an interrupted
command resumes, skipping the datasets already in `raw.csv`.

## Layout

```
simulations/
  requirements.txt, README.md   (the Makefile is in the repository root)
  config.py           every study choice: studies (scenario x spec x method grids), run scales,
                      MI, CV folds, probability bound, spline defaults, ten-covariate outcome ridge
  run_study.py        runs a study in parallel with bootstrap; writes raw.csv
  summarize.py        bias, SE, coverage tables (next to the paper's values) and heatmaps
  visualize.py        violin plots of each model's estimates per scenario, centred on the truth (make visualize)
  paper_values.py     published Table 3, for comparison
  _package.py         imports TMLEA/TMLEB (and CVTMLEA/CVTMLEB) from the missing_tmle package
  dgp/
    common.py         shared U1-U3, L_M1, L_M2, L_O, Y; the ObservedData container
    builder.py        scenario builder: true nuisances in, simulator + truth + diagnostics out
    scenarios.py      Scenarios I, II, III, built with the builder; SCENARIOS = paper + families
    families.py       families D1-D4 (x structures I, IA, IB) and stress dials
  methods/
    cc.py             complete cases, then complete-data TMLE
    mi.py             MICE (m = 50; binary variables only), then complete-data TMLE, as in the paper
    ice.py            ICE-A / ICE-B (Web Appendix G)
    ipw.py            IPW-A / IPW-B (Web Appendix G)
    tmle.py           wrapper around the package's TMLEA / TMLEB (SE from the package's influence functions)
  nuisance/
    working_models.py correct, misspecified-outcome and misspecified-exposure models
    learners.py       ML learners for TMLE's probability models
    fast_logistic.py  Newton logistic MLE used by the parametric models
  tests/              unit tests (`make test`)
  compare_to_original/  the package vs the authors' R code, dataset by dataset (see its README)
  results/            run outputs
```

## Data-generating processes

The data-generating code is written for these simulation studies, not as a
general library. The scenario builder (`dgp/builder.py`) covers a binary
exposure, a binary or numeric outcome and the paper's three missingness
structures (MNAR indicators only with `check=False`, where the methods are
not valid). The paper's scenarios (`dgp/scenarios.py`) and the D1-D4 families
(`dgp/families.py`) fix their covariates, models and calibrated intercepts,
and turn only the dials listed below. The working-model builders
(`build_paper_models`, `build_family_models` in `nuisance/working_models.py`) are
likewise written for those covariates. Other designs would need new code.

All scenarios share the covariates and outcome from Web Appendix M:
U1, U2, U3 ~ Ber(0.5); L_M1, L_M2, L_O depend on the U's; and
Y ~ Ber(expit(-1 + A - L_M1 - L_M2 - 2 L_M1 L_M2 + L_O - 2 L_M1 L_O)).
They differ in how A and the observation indicators are generated:

| Scenario | Assumption | Missing |
|---|---|---|
| I | MAR, simultaneous: {A, L_M} observed together when R = 1 | about 31% |
| II | I_A: separate R_A and joint R_L, with unmeasured U4-U6 | A 21%, L_M 18% |
| III | I_B: separate R_A, R_L1, R_L2 | A 28%, L_M1 18%, L_M2 20% |

### Building a scenario

A scenario is defined by its true nuisances with `dgp/builder.py`:

```python
from scipy.special import expit
from dgp.builder import Bernoulli, Normal, Scenario, Var

scenario = Scenario(
    'example',
    covariates=[                       # drawn in order; roles U / L_O / L_M
        Var('U1', 'U', Normal()),
        Var('L_O', 'L_O', Bernoulli(lambda covariates: expit(covariates.U1), uses='U1')),
        Var('L_M1', 'L_M', Normal(lambda covariates: .7 * covariates.U1, .5, uses='U1')),
    ],
    exposure=Bernoulli(lambda covariates: expit(covariates.L_M1 + covariates.L_O),
                       uses=('L_M1', 'L_O')),
    outcome=Bernoulli(lambda covariates: expit(-1 + covariates.A - covariates.L_M1),
                      uses=('A', 'L_M1')),
    structure='joint',                 # 'joint' (I, MAR), 'A' (I_A) or 'B' (I_B)
    missingness={'R': Bernoulli(lambda covariates: expit(1 - covariates.L_O), uses='L_O')},
)
data = scenario(rng, n)       # ObservedData, as every method expects
scenario.truth(1)             # E(Y^1): exact if discrete, else Monte Carlo
print(scenario.describe())    # missing shares and probability ranges    # missing shares and probability ranges
```

`'A'` needs indicators `R_L` and `R_A`; `'B'` needs `R_L1`, ..., `R_Lq` and
`R_A`. Each dist may read only the variables in its `uses`, and the builder
checks (by d-separation) that they imply the structure's identifying assumption,
and, in one large sample (so rare strata can be missed), that probabilities
satisfy positivity (pass
`check=False` to break it on purpose). To run it in a study, add it
to `SCENARIOS`, reference it in `config.py`, and give it working models in
`nuisance/working_models.py`: `choose_models` knows only the paper's scenarios and D1-D4,
so the example above can be simulated but not yet run as a study. Scenarios I to III are built this
way and reproduce the original hand-written versions draw for draw.

### D1-D4 families and stress dials

`dgp/families.py` defines four families on shared covariates with a
continuous confounder (U1, U2 ~ N(0, 1), U3 ~ Ber(0.5); binary L_O and
L_M2; continuous L_M1 = 0.7 U1 - 0.5 U2 + 0.5 e):

| Family | Generating predictors (A, R) | Outcome | E(Y^1) |
|---|---|---|---|
| D1 | linear | linear | 0.4257 |
| D2 | nonlinear (sin, interaction, thresholds) | linear | 0.4257 |
| D3 | linear | nonlinear (square, threshold, A x L_M1) | 0.4370 |
| D4 | nonlinear | nonlinear | 0.4370 |

"Linear" describes the generating logits given L and the U's. In IA and IB the
fitted probability models average over U4-U6, so they are not exactly linear in D1/D3.

Each comes in structures I (joint MAR), IA and IB, named `D2-I`, `D2-IA`,
`D2-IB`, with the paper's Scenario I, II or III as the missingness template.
Intercepts are calibrated so 30% of A is missing (and 20% of each L_M in
IA/IB). L_M is ordered (L_M2, L_M1), binary first. Truth is Monte Carlo
(10^7 draws, MC SE under 1e-4).

Stress dials, on D2 in structure I: positivity (`D2-I-pos2`, `D2-I-pos3`
scale the exposure's linear predictor by 2 and 3), missingness rate
(`D2-I-miss15`, `D2-I-miss50`), and sample size (the `families_n` study, one run per
n in `FAMILY_SAMPLE_SIZES` in `config.py` = 500 to 10,000, in one run folder).

Missingness shape, in IA and IB: by default D2 and D4 have nonlinear
missingness models and D1 and D3 linear ones. `D1-IA-nlmiss` and
`D1-IB-nlmiss` give D1 nonlinear missingness, and `D2-IA-linmiss` and
`D2-IB-linmiss` give D2 linear missingness, so the `families_missing_shape` study
crosses exposure shape with missingness shape. `make_family(family,
structure, gamma, missing_share, missingness)` builds any other combination
of these dials.

The family studies run TMLE only (TMLE-A in I and IA, TMLE-B in IB), each with
four pi learners, `logistic_main`, `spline` (spline logistic regression), and
`spline_int2` and `spline_int3` (with two-way and three-way interactions of the
covariates' bases), under two outcome specs:

- `main_effects`: the outcome GLM on A, L_O, L_M1, L_M2 (mildly wrong in
  D1/D2, clearly wrong in D3/D4).
- `true_outcome`: the generating outcome terms (exactly correct in every
  structure).

The probability models (exposure, exposure_observed, confounder_observed) come from the learner; backward
regressions have only binary inputs and stay saturated. The spline learner
(`SplineLogistic` in `nuisance/learners.py`) puts cubic splines (5 knots) on
the continuous columns, keeps binary columns as they are, and fits an
L2-penalized logistic regression. The paper also reports TMLE with HAL
(via the R package hal9001) in one sentence; the authors' code does not
include it, and it is not used here. Settings are changed in Python only, in a study in `config.py`:

```python
'my_study': dict(_FAMILY_STUDY, scenarios=['D2-I'],
                 learners=['spline', ('lr_l1', LogisticRegression(penalty='l1', solver='saga'))],
                 learner_params={'spline': {'n_knots': 8}}),
```

A learner is a built-in name (`logistic_main`, `spline`, `spline_int2`, `spline_int3`), any
classifier object with `fit` and `predict_proba`, or a `(name, model)` pair;
`learner_params` overrides a built-in learner's defaults. The same arguments
work in `choose_models(spec, meta, learner, 'TMLE', learner_params)`. A model
object is copied for each fit and any unset `random_state` (nested ones
too) gets the dataset's seed. settings.json records it by its `repr`, so a
resumed run notices most but not all changes to it. With more than one
job it must be picklable (no lambdas).

```bash
make families                            # all five family studies
make families-boot                       # families, TMLE-A/B, 100 x 100 bootstraps
make families-cv-boot                    # families, TMLE-A/B and CV-TMLE-A/B, 100 x 100
make families-cv-only-boot               # families, CV-TMLE-A/B only, 100 x 100
```

The method `CVTMLE` runs the package's cross-fitted TMLE-A/B (`CVTMLEA` /
`CVTMLEB`, 5 folds, `CV_FOLDS` in `config.py`) with the same probability models; its labels are CVTMLE-A and CVTMLE-B.


Seeds: the paper's scenarios keep their seed index, so the same datasets are
drawn as in earlier runs (MI's imputation draws changed, so MI estimates differ); new scenarios get a stable index from their name.

For the family studies, not compared with the authors' R code, `make families` runs
500 datasets with no bootstrap at n = 2,500. A study's
`sizes` in `config.py` overrides n, and a run with n other than 2,500 gets
`_n<n>` in its folder name.

Every study choice is in `config.py`, and the Makefile lists it as a
prerequisite of every run, so editing it reruns the studies, then the
summaries and plots. Each run folder has a `settings.json` recording what it
used (including MI's m and iterations, the CV folds, the probability bound
and the ten-covariate outcome ridge) and a fingerprint of the simulation
code (`code_hash`: config.py, run_study.py, dgp/, methods/, nuisance/ and the
package). An interrupted run resumes only when both are unchanged; if either
differs, `run_study.py` deletes the run folder and starts it over. Datasets
with missing rows are rerun. A bootstrap interval needs at
least 95% of its resamples to succeed (`MIN_BOOT_SUCCESS` in `config.py`);
the summary reports the failure rate and the number of intervals.

## Methods and model specifications

Each study runs every method under three specifications (Web Appendix M):

- **correct**: the outcome model is the data-generating model; the exposure
  and missingness models are saturated.
- **misspecified_outcome**: logit T1 = k0 + k1 A + k2 L_O + k3 L_M1 L_M2.
- **misspecified_exposure**: logit pi_A = a0 + a1 L_O + a2 L_M2.

In Scenario II, the misspecified-exposure spec also misspecifies pi_RA (L_O + L_M2), as in the authors' code.

Backward (pseudo-outcome) regressions are saturated. The package fits models
on the columns it is given, so each specification is passed in as a model
object that builds its own design matrix (`nuisance/working_models.py`).

The method variant follows the scenario's assumption (ICE-A in I and II,
ICE-B in III). A suffixed name such as `TMLE-A` forces a variant.
Only the main paper's simulations are recreated; the supplement-only
studies (Web Appendix M.1 and M.2) are out of scope.

### Differences from the authors' MI code

`methods/mi.py` follows the paper's description (MI, then complete-data TMLE)
but is not a copy of the authors' `MI_tmle/MICE1*.R` scripts:

1. Their imputation model also uses an L_O * Y predictor (`LOY`); ours uses
   main effects of Y, L_O, A, L_M only.
2. They use R `mice` (`method = 'logreg'`, `seed = 1989` in every dataset);
   ours is a Python re-implementation of mice's logreg method, so the
   imputations match theirs in distribution only, not draw for draw.
3. Their analysis step on each imputed dataset is pi_A = LO + LM1 + LM2 plus a
   1/pi_A-weighted outcome regression on the A = 1 rows; ours is standard
   complete-data TMLE via the package's `TMLEA`, as the paper's text describes.
4. Their spec formulas inside MI differ (e.g. their misspecified outcome model
   has no A and is fit on the A = 1 rows).

MI therefore matches the paper at the summary level only (bias and SE within
about 2 Monte Carlo SEs) and is not part of `compare_to_original/`.

## Inference

By default (`make paper-replication`, scale `r1000_b0`) runs have no bootstrap: only
TMLE gets confidence intervals, from its EIF-based SE. The `-boot` targets
add the paper's nonparametric bootstrap (1,000 resamples with
`make paper-replication-boot`, scale `paper`). `raw.csv` stores the bootstrap SE, Wald
intervals (estimate +/- 1.96 SE) and percentile intervals. TMLE rows also
carry an EIF-based SE, which the paper used for its HAL results and which we
use for the ML learners, where the bootstrap would be very slow.

Every method sees the same datasets and the same bootstrap resamples, so
comparisons between methods are paired.

## Machine-learning probability models

`make tmle-learner LEARNER={logistic_main, spline}` replaces the exposure,
exposure_observed and confounder_observed models in TMLE (the package's estimators interface), running TMLE only. `LEARNER=spec`
(called `parametric` in earlier results) keeps the spec's own probability models, and
the other methods always use them. `choose_models(spec, meta, learner,
method, learner_params)` in `nuisance/working_models.py` returns every model a method
fits. The
outcome model stays as the specification says, so `misspecified_outcome` with
an ML learner asks whether flexible probability models keep TMLE consistent. Models are
fit in-sample, as in the paper's Algorithm 1 (no cross-fitting). ML
probabilities are bounded to [0.001, 0.999].

Neural networks, random forests and gradient boosting were removed as
learners: their probabilities go to 0 and 1 too readily, which inflates the
1/pi weights. With an in-sample MLP on Table 3 the point estimates stayed
close to unbiased, but the influence-function SE was unreliable (coverage 85%
in Scenario I, 99-100% in II and III), and cross-fitting did not fix it. (The
large-n ten-covariate study keeps a calibrated MLP as one learner.) The same SE also under-covers
with logistic models when the exposure model is misspecified (88% and 92%),
where the paper used the bootstrap.

The paper's covariates are three binary variables, so a saturated logistic
model is already correct, and ML can only match it, not beat it. Richer DGPs
(the D1-D4 families) are where the learners should matter.

## Runtime

At n = 2,500 one fit takes about 3 to 17 ms for CC, ICE, IPW and TMLE, and
about 1.4 s for MI (50 imputations x 5 chained-equation iterations). The
authors' released code computes point estimates only (no bootstrap): that
design (1,000 datasets, no bootstrap, all five methods) takes about 22 minutes on
10 cores. With 1,000 bootstraps MI dominates and the full study takes days;
TMLE alone with 1,000 bootstraps is a few hours on 10 cores.
