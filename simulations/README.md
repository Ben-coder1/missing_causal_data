# Simulation study (Python)

A Python recreation of the simulation study in Wen and McGee, "Estimating
average causal effects with incomplete exposure and confounders" (JCI,
2023), built on the TMLE-A and TMLE-B implementations in
`../python_package`. On top of the replication it adds machine-learning
learners for the exposure and missingness models (the pi models).

The package is used as is. Everything in this folder calls it from outside.

## Quick start

Run `make` from the repository root (the Makefile lives there):

```bash
make install        # numpy, scipy, scikit-learn, statsmodels, pandas, matplotlib, tqdm
make test           # unit tests
make smoke          # 4 datasets x 10 bootstraps: checks the whole pipeline in about a minute
make study-small    # 100 datasets x 100 bootstraps
make study          # the paper's scale: 1,000 datasets x 1,000 bootstraps
make ml-small       # step 3: TMLE with MLP pi models (LEARNER=), 100 datasets, EIF-based CIs
make compare-original  # the package vs the authors' R code on their own datasets (needs R)
make profile        # where the time goes, per method
make help           # every target and variable
```

Set `JOBS=` to control parallel workers (default: all cores) and `STUDY=` or
`STUDIES=` to pick studies. Runs write to `results/<study>_<scale>/` and can
be resumed: rerunning the same command skips the datasets already in
`raw.csv`.

## Layout

```
simulations/
  requirements.txt, README.md   (the Makefile is in the repository root)
  config.py           studies (scenario x spec x method grids) and run scales
  run_study.py        runs a study in parallel with bootstrap; writes raw.csv
  summarize.py        bias, SE, coverage tables (next to the paper's values) and heatmaps
  profile_methods.py  cProfile of each method and a runtime-share heatmap
  paper_values.py     published Table 3, for comparison
  _package.py         loads TMLEA/TMLEB from ../python_package/src
  dgp/
    common.py         shared U1-U3, L_M1, L_M2, L_O, Y; the ObservedData container
    scenarios.py      one function per scenario: I, II, III
    truth.py          exact E(Y^a) by enumeration (0.2876; the paper reports 0.288)
  methods/
    cc.py             complete cases, then complete-data TMLE
    mi.py             MICE (m = 50, as in the authors' code; logistic imputation), then complete-data TMLE
    ice.py            ICE-A / ICE-B / ICE-C (Web Appendix G)
    ipw.py            IPW-A / IPW-B / IPW-C (Web Appendix G)
    tmle.py           wrapper around the package's TMLEA / TMLEB (SE from the package's influence functions)
  nuisance/
    specs.py          correct, misspecified-outcome and misspecified-exposure models
    learners.py       ML learners for TMLE's pi models (step 3)
    fast_logistic.py  Newton logistic MLE used by the parametric models
  tests/              unit tests (`make test`)
  compare_to_original/  the package vs the authors' R code, dataset by dataset (see its README)
  results/            run outputs
```

## Data-generating processes

All scenarios share the covariates and outcome from Web Appendix M:
U1, U2, U3 ~ Ber(0.5); L_M1, L_M2, L_O depend on the U's; and
Y ~ Ber(expit(-1 + A - L_M1 - L_M2 - 2 L_M1 L_M2 + L_O - 2 L_M1 L_O)).
They differ in how A and the observation indicators are generated:

| Scenario | Assumption | Missing |
|---|---|---|
| I | MAR, simultaneous: {A, L_M} observed together when R = 1 | about 31% |
| II | I_A: separate R_A and joint R_L, with unmeasured U4-U6 | A 21%, L_M 18% |
| III | I_B: separate R_A, R_L1, R_L2 | A 28%, L_M1 18%, L_M2 20% |

To add a data-generating process, write a function `(rng, n) -> ObservedData`
in `dgp/scenarios.py`, add it to `SCENARIOS`, and reference it in a study in
`config.py`. (New DGPs are step 4, which we'll agree on first.)

## Methods and model specifications

Each study runs every method under three specifications (Web Appendix M):

- **correct**: the outcome model is the data-generating model; the exposure
  and missingness models are saturated.
- **misspecified_outcome**: logit T1 = k0 + k1 A + k2 L_O + k3 L_M1 L_M2.
- **misspecified_exposure**: logit pi_A = a0 + a1 L_O + a2 L_M2.

In Scenario II, the misspecified-exposure spec also misspecifies pi_RA (L_O + L_M2), as in the authors' code.

Backward (pseudo-outcome) regressions are saturated. The package fits models
on the columns it is given, so each specification is passed in as a model
object that builds its own design matrix (`nuisance/specs.py`).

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

As in the paper, confidence intervals come from a nonparametric bootstrap
(1,000 resamples at full scale). `raw.csv` stores the bootstrap SE, Wald
intervals (estimate +/- 1.96 SE) and percentile intervals. TMLE rows also
carry an EIF-based SE, which the paper used for its HAL results and which we
use for the ML learners, where the bootstrap would be very slow.

Every method sees the same datasets and the same bootstrap resamples, so
comparisons between methods are paired.

## Step 3: machine-learning pi models

`--learner {logistic_main, rf, gbm, mlp}` replaces pi_A, pi_RA and pi_RL in
TMLE (the package's estimators interface; other methods stay parametric). The
outcome model stays as the specification says, so `misspecified_outcome` with
an ML learner asks whether flexible pi models keep TMLE consistent. Models are
fit in-sample, as in the paper's Algorithm 1 (no cross-fitting). ML
probabilities are bounded to [0.001, 0.999]. `--methods TMLE` runs TMLE only.

With in-sample MLP pi models the point estimates stay close to unbiased, but
the influence-function SE is unreliable (coverage 85% in Scenario I, 99-100%
in II and III, `results/table3_r1000_b0_mlp_TMLE/`), as the paper's
conditions for that variance estimator warn. The same SE also under-covers
with logistic models when the exposure model is misspecified (88% and 92%),
where the paper used the bootstrap.

The paper's covariates are three binary variables, so a saturated logistic
model is already correct, and ML can only match it, not beat it. Richer DGPs
(step 4) are where the learners should matter.

## Runtime

At n = 2,500 one fit takes about 3 to 17 ms for CC, ICE, IPW and TMLE, and
about 1.4 s for MI (50 imputations x 5 chained-equation iterations). The
authors' released code computes point estimates only (no bootstrap): that
design (`--reps 1000 --boot 0`, all five methods) takes about 22 minutes on
10 cores. With 1,000 bootstraps MI dominates and the full study takes days;
TMLE alone with 1,000 bootstraps is a few hours on 10 cores.
