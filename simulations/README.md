# Simulation study (Python)

These simulations reproduce Table 3 of Wen and McGee (2026).
[Estimating average causal effects with incomplete exposure and confounders,
*Journal of Causal Inference*, 14(1), 20230083](https://doi.org/10.1515/jci-2023-0083).

The studies use the [`missing_tmle` package](../missing_tmle/README.md) to
demonstrate how its estimators work in practice. The extensions compare
probability learners across new data-generating processes, including the
[D1–D4 stress dials](#stress-dials) and [ten-covariate designs](#ten-covariate-designs).
They examine different nuisance-model misspecifications, including runs
where both the outcome and exposure models are misspecified.

## Quick start

Run `make` from the repository root (the Makefile lives there):

```bash
make install                       # install the packages in requirements.txt
make test                          # unit tests
make smoke                         # 4 datasets x 10 bootstraps: checks the whole pipeline in about a minute
make paper-replication             # 1,000 datasets, no bootstrap (TMLE gets EIF-based CIs)
make paper-replication-boot        # the paper's scale: 1,000 datasets x 1,000 bootstraps
make paper-replication-boot-small  # 100 datasets x 100 bootstraps
make tmle-learner                  # TMLE with ML probability models (LEARNER=), 100 datasets, EIF-based CIs
make compare-original              # compare with the authors' code (requires R and its dependencies)
make all                           # every no-bootstrap study, then tables and violin plots
```

Set `JOBS=` to control parallel workers. The `paper-replication-no-mi*`
targets run the replication without multiple imputation. See
[Run outputs](#run-outputs) for folder names and the files each command writes.

## Layout

```
simulations/
  requirements.txt, README.md   (the Makefile is in the repository root)
  config.py           every study choice: studies (scenario x spec x method grids), run scales,
                      MI, CV folds, probability bound, spline defaults, ten-covariate outcome ridge
  run_study.py        runs a study with optional bootstrapping; writes raw.csv
  summarize.py        bias, SE, coverage tables (next to the paper's values) and heatmaps
  visualize.py        violin plots of each model's estimates per scenario, centred on the truth (make visualize)
  paper_values.py     published Table 3, for comparison
  _package.py         imports TMLEA/TMLEB (and CVTMLEA/CVTMLEB) from the missing_tmle package
  dgp/
    common.py         the shared ObservedData container
    builder.py        scenario builder: true nuisances in, simulator + truth + diagnostics out
    scenarios.py      paper Scenarios I–III and the registry of all study designs
    families.py       families D1-D4 (x structures I, IA, IB) and stress dials
    many_covariates.py  ten-covariate designs with normal and heavy-tailed noise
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

The [scenario builder](dgp/builder.py) supports a binary exposure, a binary
or numeric outcome, and the paper's three missingness structures. These
include joint missingness at random (MAR) and the paper's two missing-not-at-random
(MNAR) structures. The [scenario registry](dgp/scenarios.py) contains the three
paper scenarios, 20 D1–D4 variants, and eight ten-covariate designs.

### Paper scenarios I–III

The three paper scenarios share the covariates and outcome from Web Appendix M.
The unmeasured variables $U_1$, $U_2$, and $U_3$ are independent Bernoulli draws
with probability $0.5$. The binary confounders $L_{M,1}$, $L_{M,2}$, and $L_O$
are generated from those variables. The binary outcome has the logit

```math
\begin{aligned}
\operatorname{logit}\Pr(Y=1\mid A,L)
  ={}& -1 + A - L_{M,1} - L_{M,2} + L_O \\
     & {}- 2 L_{M,1}L_{M,2} - 2 L_{M,1}L_O .
\end{aligned}
```

The scenarios differ in how the exposure and observation indicators are
generated.

| Scenario | Assumption | Missing |
|---|---|---|
| I | Joint MAR. One indicator $R$ controls observation of $A$ and $L_M$. | About 31% for both |
| II | Separate $R_A$ and joint $R_L$, with unmeasured $U_4$ through $U_6$. | $A$ 21%, $L_M$ 18% |
| III | Separate indicators $R_A$, $R_{L,1}$, and $R_{L,2}$. | $A$ 28%, $L_{M,1}$ 18%, $L_{M,2}$ 20% |

These are marginal missingness rates. In Scenario III, the second confounder's
observation logit depends on the first confounder's value. TMLE-B fits that
observation model among rows where the first confounder is observed.

### Building a scenario

A scenario is defined by its true nuisances with `dgp/builder.py`:

```python
import numpy as np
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
data = scenario(np.random.default_rng(1), 1_000)
scenario.truth(1)
print(scenario.describe())
```

Structure `'A'` needs `R_L` and `R_A`. Structure `'B'` needs one indicator
per potentially missing confounder, `R_L1` through `R_Lq`, plus `R_A`.
Each distribution can read the variables it declares in `uses`. The builder
checks the identifying assumptions by d-separation and checks positivity
in a large simulated draw. Use `check=False` to skip these checks when
deliberately simulating a violation.

To run a new scenario in a study, add it to `SCENARIOS`, reference it in
[`config.py`](config.py), and provide working models in
[`nuisance/working_models.py`](nuisance/working_models.py). The existing model
builders cover the paper scenarios, D1–D4 families, and ten-covariate designs.
Scenarios I–III reproduce the earlier hand-written Python generators
draw for draw.

### D1-D4 families

[`dgp/families.py`](dgp/families.py) defines four families with two
binary confounders ($L_O$ and $L_{M,2}$) and one continuous confounder
($L_{M,1}$). The unmeasured $U_1$ and $U_2$ are standard normal and
$U_3$ is Bernoulli with probability $0.5$. The continuous confounder is

```math
L_{M,1} = 0.7 U_1 - 0.5 U_2 + 0.5 e, \qquad e \sim N(0,1).
```

| Family | Exposure logit | Default missingness logit in IA/IB | Outcome logit | $\mathbb{E}[Y^{1}]$ |
|---|---|---|---|---:|
| D1 | Main effects | Main effects | Main effects plus $L_{M,1}L_O$ | 0.4257 |
| D2 | Sine and interaction terms | Adds nonlinear terms | Main effects plus $L_{M,1}L_O$ | 0.4257 |
| D3 | Main effects | Main effects | Main effects, a square, a threshold interaction, and $A L_{M,1}$ | 0.4370 |
| D4 | Sine and interaction terms | Adds nonlinear terms | Main effects, a square, a threshold interaction, and $A L_{M,1}$ | 0.4370 |

The table describes the generating logits conditional on their inputs,
including unmeasured variables where applicable. In IA and IB, the
probabilities available to the estimator average over unmeasured variables
and can be nonlinear even when the generating logit has only main effects.

Each family comes in structures I (joint MAR), IA, and IB, with names such
as `D2-I`, `D2-IA`, and `D2-IB`. In structure I, the same joint
observation model depends on $L_O$ across all four families. In IA and IB,
the default nonlinear version adds a threshold in $L_{M,1}$ to the
exposure observation logit. In IB it also adds an $L_O L_{M,2}$ interaction
to the observation logit for the second confounder. Intercepts are
calibrated so about 30% of exposure values are missing and, in IA and IB,
about 20% of values in each potentially missing confounder are missing.
The package receives the confounders in the order $L_{M,2}$, $L_{M,1}$,
so the first potentially missing confounder used by TMLE-B is binary.
The reference values for $\mathbb{E}[Y^{1}]$ use 10 million Monte Carlo draws,
with Monte Carlo standard errors below $10^{-4}$.

#### Stress dials

The [scenario definitions](dgp/families.py#L295) register the named variants,
and the [study settings](config.py#L41) select which variants and sample sizes to run.

| Dial | Designs and settings |
|---|---|
| Positivity | `D2-I-pos2` and `D2-I-pos3` multiply the exposure logit by 2 or 3 to weaken overlap. |
| Missingness rate | `D2-I-miss15` and `D2-I-miss50` shift the joint observation intercept to give about 15% or 50% missing exposure. |
| Sample size | `families_n` runs `D2-I` and `D4-I` at 500, 1,000, 2,500, 5,000, and 10,000 observations in one run folder. |
| Missingness shape | `D1-IA-nlmiss` and `D1-IB-nlmiss` give D1 nonlinear missingness. `D2-IA-linmiss` and `D2-IB-linmiss` give D2 main-effects missingness. This crosses exposure and missingness shapes while holding the outcome model fixed. |

[`make_family`](dgp/families.py#L170) accepts these settings through
`gamma`, `missing_share`, and `missingness`, subject to the combinations
supported for each structure.

#### Estimators and working models

The main family study compares TMLE with CV-TMLE. The [stress-dial
studies](#stress-dials) use TMLE. Structures I and IA use the A variants,
and IB uses the B variants. The studies use `logistic_main`, `spline`,
`spline_int2`, and `spline_int3` for the exposure and missingness models,
under two outcome specifications.

- `main_effects` fits a main-effects outcome logit. It omits the
  $L_{M,1}L_O$ interaction in D1 and D2 and the nonlinear terms in D3 and D4.
- `true_outcome` includes the generating outcome terms.

The backward regressions have binary predictors and use saturated models.
The spline learners use cubic splines with five knots for continuous
predictors, retain binary predictors, and fit L2-penalized logistic
regression. The two interaction learners add products of the predictor bases.
Customize learner settings in [`config.py`](config.py).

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
The paper scenarios use fixed seed indices. The additional designs use
stable indices derived from their scenario names.

`make families` runs 500 datasets per scenario and sample size with no
bootstrap. The default sample size is 2,500. The `families_n` study uses the
sample sizes listed under [Stress dials](#stress-dials).

### Ten-covariate designs

[`dgp/many_covariates.py`](dgp/many_covariates.py) defines one fully observed
binary confounder and nine potentially missing confounders: five continuous
and four binary. A single indicator $R$ controls whether the exposure and
the nine confounders are observed together. About 30% of rows have this
block missing.

The exposure and outcome share a covariate function $f(L)$. Their
generating logits and the joint observation logit are

```math
\begin{aligned}
\operatorname{logit}\Pr(A=1\mid L)
  &= -0.2 + f(L), \\
\operatorname{logit}\Pr(Y=1\mid A,L)
  &= -0.5 + A + f(L) - 0.5 A L_{M,1}, \\
\operatorname{logit}\Pr(R=1\mid L_O)
  &= 1.704 - 1.5L_O .
\end{aligned}
```

| Suffix | Covariate function $f(L)$ |
|---|---|
| `linear` | Main effects |
| `additive` | Nonlinear functions of individual covariates |
| `interactions` | Main effects with two- and three-way interactions |
| `smooth` | Smooth, nonlinear interactions among covariates |
| `riskscore` | A sine transformation of a six-covariate score, plus binary main effects |

`K10-` designs use normal noise for the continuous covariates.
`K10t-` designs use Student's $t$ noise with five degrees of freedom,
scaled to the same variance.

| Make target | Designs | Sample sizes | Datasets per design and size |
|---|---|---:|---:|
| `make many-covariates` | `K10-linear`, `K10-additive`, `K10-interactions` | 100 | 500 |
| `make many-covariates-t5` | `K10t-linear`, `K10t-additive`, `K10t-interactions` | 100, 500 | 500 |
| `make many-covariates-large-n` | `K10-interactions`, `K10-smooth`, `K10-riskscore` | 5,000, 10,000 | 250 |

All three compare TMLE-A and CV-TMLE-A without bootstrap resampling. The
large-sample study adds a calibrated multilayer perceptron (MLP) to the
four probability learners used elsewhere. Both outcome specifications
use L2-penalized logistic fits. `true_outcome` uses the generating terms.
`main_effects` omits the interaction between $A$ and $L_{M,1}$ in every
design, including `K10-linear`. In `K10-interactions`, pairing that
outcome fit with main-effects logistic exposure regression misspecifies
both models.

## Methods and model specifications

The Table 3 replication uses three specifications from Web Appendix M.
`correct` uses the generating outcome terms and saturated exposure and
missingness models. The other two specifications use the following
working logits.

**`misspecified_outcome`**

```math
\operatorname{logit} T_1
  = \kappa_0 + \kappa_1 A + \kappa_2 L_O + \kappa_3 L_{M,1}L_{M,2}.
```

**`misspecified_exposure`**

```math
\operatorname{logit} \pi_A
  = \alpha_0 + \alpha_1 L_O + \alpha_2 L_{M,2}.
```

In Scenario II, `misspecified_exposure` also fits the exposure observation
logit using only $L_O$ and $L_{M,2}$ as predictors, following the authors' code.
The [D1–D4 families](#d1-d4-families) and
[ten-covariate designs](#ten-covariate-designs) use `main_effects` and
`true_outcome`, and vary the probability learner.

Backward (pseudo-outcome) regressions are saturated. The package fits models
on the columns it is given, so each specification is passed in as a model
object that builds its own design matrix (`nuisance/working_models.py`).

The method variant follows the scenario's assumption. For example, the
replication uses ICE-A in I and II and ICE-B in III. A suffixed method
name such as `TMLE-A` forces a variant.

### Differences from the authors' MI code

`methods/mi.py` follows the paper's description (MI, then complete-data TMLE)
but is not a copy of the authors' `MI_tmle/MICE1*.R` scripts:

1. Their imputation model includes the interaction $L_OY$ (`LOY`). Our
   imputation model uses main effects of $Y$, $L_O$, $A$, and $L_M$.
2. They use R `mice` with `method = 'logreg'` and `seed = 1989` in every
   dataset. The Python implementation uses its own draws from the logistic
   imputation model.
3. On each imputed dataset, their script models the exposure using $L_O$,
   $L_{M,1}$, and $L_{M,2}$ and fits an inverse-probability weighted outcome
   regression in the exposed group. The Python study uses complete-data
   TMLE via the package's `TMLEA`, following the paper's description.
4. Their working models inside MI differ. For example, their misspecified
   outcome fit uses the exposed group and omits the exposure predictor.

MI therefore matches the paper at the summary level only (bias and SE within
about 2 Monte Carlo SEs) and is not part of `compare_to_original/`.

## Inference

The default Table 3 replication (`make paper-replication`) skips bootstrap
resampling. TMLE and CV-TMLE provide estimated standard errors from the
estimated influence function. The `-boot` targets add nonparametric
bootstrap resampling. `make paper-replication-boot` uses the paper's
1,000 resamples per dataset.

When a bootstrap run succeeds, `raw.csv` stores the estimated bootstrap
standard error and percentile interval endpoints. The summary computes
coverage for the percentile interval and for the 95% Wald interval

```math
\widehat{\psi} \;\pm\; 1.96\,\widehat{\mathrm{SE}}_{\mathrm{boot}} .
```

The summary also reports influence-function interval coverage when
available. A bootstrap interval requires at least two successful
resamples and a success rate of at least 95% (`MIN_BOOT_SUCCESS` in
[`config.py`](config.py)).

Every method sees the same datasets and the same bootstrap resamples, so
comparisons between methods are paired.

## Run outputs

Run folders live under `results/<group>/<study>_<scale>/`, with groups
`paper_replication/`, `families/`, and `many_covariates/`. A single
non-default sample size adds a suffix such as `_n100`. A study with
several sample sizes keeps them in one folder. The label `r1000_b0`
means 1,000 simulated datasets per scenario and sample size, with zero
bootstrap resamples per dataset.

| Command | Where the results appear |
|---|---|
| Simulation targets such as `make paper-replication` | Create `raw.csv` and `settings.json` in the run folder. Progress messages go to the terminal. The raw table includes estimates, timings, and any fitting errors. |
| `make summarize` | Writes `summary.csv` and `summary.md` for each run with `raw.csv`. It writes `heatmap_coverage.png` when coverage is available and `paper_replication_comparison.md` when results match rows in Table 3. |
| `make visualize` | Writes violin plot PNGs for each run with `raw.csv`. It puts multiple sample sizes side by side and gives separate figures for TMLE and CV-TMLE when the run compares several learners across those methods. |
| `make all` | Runs the default no-bootstrap studies, then summarizes and plots their results. |
| `make compare-original` | Exports the authors' R datasets and estimates, runs the Python package on those datasets, and writes `compare_summary.md`. See the [comparison README](compare_to_original/README.md) for R dependencies and file paths. |

`settings.json` records the design, methods, learners, and fitting settings,
along with a `code_hash` fingerprint of the study and package code. An
interrupted run resumes from `raw.csv` when its settings and fingerprint
match. Changed settings or code cause the runner to start the run folder over.

## Machine-learning probability models

`make tmle-learner LEARNER=spline` fits in-sample TMLE with spline
logistic regression for the exposure and observation probabilities. Use
`LEARNER=logistic_main` for main-effects logistic regression or
`LEARNER=spec` to use the specification's probability models. The chosen
learner applies to studies without a learner list of their own, such as
the Table 3 replication.

Changing the probability learner leaves the outcome specification in place.
Using `misspecified_outcome` with a flexible probability learner tests
performance when the outcome model is misspecified. The simulation code
bounds predicted probabilities to `[0.001, 0.999]` for flexible learners
such as the spline models and the calibrated MLP.

## Runtime

| Run | Runtime |
|---|---|
| Table 3 replication with 1,000 datasets per scenario and no bootstrap | 22 minutes on 10 cores |
| Full Table 3 replication with 1,000 bootstrap resamples per dataset | Days on a laptop |
| TMLE alone with 1,000 bootstrap resamples per dataset | A few hours on 10 cores |
| One fit at $n=2{,}500$ for complete-case analysis, ICE, IPW, or TMLE | About 3–17 ms |
| One multiple-imputation fit at $n=2{,}500$ | About 1.4 seconds |
