"""Study definitions, run scales and the methods' settings.

Every study choice lives here, and the Makefile lists this file as a
prerequisite of every run, so changing anything in it reruns the studies
(and then the summaries and plots).

A study is a grid of scenarios x specifications x methods. Scales set the
number of simulated datasets (reps) and bootstrap resamples (boot); the
paper's design is the 'paper' scale; the default, 'r1000_b0', is the
paper's 1,000 datasets without the bootstrap.

STUDIES maps a study name (run_study.py --study) to a dict with keys:
    scenarios   names in dgp.SCENARIOS
    specs       working-model specs: PAPER_SPECS for the paper's scenarios,
                FAMILY_SPECS ('main_effects', 'true_outcome') for D1-D4 and K10
    methods     names in methods.METHODS ('CC', 'MI', 'ICE', 'IPW', 'TMLE',
                'CVTMLE'), optionally with a variant suffix ('TMLE-B')
    learners    optional; TMLE/CVTMLE's probability models, each a built-in name
                (nuisance.learners.LEARNERS), a classifier object with fit and
                predict_proba, or a (name, model) pair. Without it the
                --learner option is used. Other methods always use the spec.
    learner_params  optional; {built-in learner name: settings overriding
                its LEARNER_DEFAULTS}, e.g. {'spline': {'n_knots': 8}}
    sizes       optional; sample sizes, all kept in one run folder (raw.csv
                has an n column). Without it the scale's n is used.

SCALES maps a scale name (--scale) to {'reps': datasets per scenario,
'boot': bootstrap resamples per dataset (0 = none), 'n': sample size}.

The methods' settings (MI, CV-TMLE folds, the ML probability bound, the
spline learners' defaults, the ten-covariate outcome ridge) are at the end.
They are saved in each run's settings.json (the spline defaults for the
learners the run uses), so a run is never resumed with different values.
"""

from sklearn.calibration import CalibratedClassifierCV
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Sample sizes of the families_n study.
FAMILY_SAMPLE_SIZES = (500, 1000, 2500, 5000, 10000)

STUDIES = {
    # Replication of the main paper's Table 3.
    'paper_replication': {
        'scenarios': ['I', 'II', 'III'],
        'specs': ['correct', 'misspecified_outcome', 'misspecified_exposure'],
        'methods': ['CC', 'MI', 'ICE', 'IPW', 'TMLE'],
    },
}
# The replication without MI, which takes most of the run time (50 imputations per fit).
STUDIES['paper_replication_no_mi'] = dict(STUDIES['paper_replication'], methods=['CC', 'ICE', 'IPW', 'TMLE'])

# The D1-D4 families (dgp/families.py): TMLE only; logistic_main, spline logistic (main
# effects, two-way and three-way interactions) probability models.
_FAMILY_CELLS = [f'{f}-{s}' for f in ('D1', 'D2', 'D3', 'D4') for s in ('I', 'IA', 'IB')]
_FAMILY_STUDY = {'specs': ['main_effects', 'true_outcome'], 'methods': ['TMLE'],
                 'learners': ['logistic_main', 'spline', 'spline_int2', 'spline_int3']}
STUDIES.update({
    'families': dict(_FAMILY_STUDY, scenarios=_FAMILY_CELLS),
    'families_positivity': dict(_FAMILY_STUDY, scenarios=['D2-I', 'D2-I-pos2', 'D2-I-pos3']),
    'families_missing': dict(_FAMILY_STUDY, scenarios=['D2-I-miss15', 'D2-I', 'D2-I-miss50']),
    # Sample-size dial: every n in FAMILY_SAMPLE_SIZES, in one run folder.
    'families_n': dict(_FAMILY_STUDY, scenarios=['D2-I', 'D4-I'], sizes=list(FAMILY_SAMPLE_SIZES)),
    # Missingness shape crossed with exposure shape (IA and IB): linear or
    # nonlinear exposure x linear or nonlinear missingness, outcome linear.
    'families_missing_shape': dict(_FAMILY_STUDY, scenarios=[
        name for s in ('IA', 'IB')
        for name in (f'D1-{s}', f'D1-{s}-nlmiss', f'D2-{s}-linmiss', f'D2-{s}')]),
})
# The families study with cross-fitted TMLE-A/B (5 folds): alongside the
# in-sample fits, and on its own.
STUDIES['families_tmle_and_cv'] = dict(STUDIES['families'], methods=['TMLE', 'CVTMLE'])
STUDIES['families_cv_only'] = dict(STUDIES['families'], methods=['CVTMLE'])
# Ten covariates at n = 100 (dgp/many_covariates.py): linear, additive
# nonlinear and interaction shapes; TMLE-A and CV-TMLE-A with every learner.
STUDIES['many_covariates'] = dict(
    _FAMILY_STUDY, methods=['TMLE', 'CVTMLE'], sizes=[100],
    scenarios=['K10-linear', 'K10-additive', 'K10-interactions'])
# The same with heavy-tailed (t5) continuous covariates, at n = 100 and 500.
STUDIES['many_covariates_t5'] = dict(
    STUDIES['many_covariates'], sizes=[100, 500],
    scenarios=['K10t-linear', 'K10t-additive', 'K10t-interactions'])
# Where an MLP might earn its keep: large n and smooth higher-order
# interactions. The MLP stops early and its probabilities are Platt-calibrated
# (3-fold); it is used in this study only.
MLP = ('mlp', CalibratedClassifierCV(make_pipeline(StandardScaler(), MLPClassifier(
    hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True, max_iter=500)),
    method='sigmoid', cv=3))
STUDIES['many_covariates_large_n'] = dict(
    STUDIES['many_covariates'], sizes=[5000, 10000],
    scenarios=['K10-interactions', 'K10-smooth', 'K10-riskscore'],
    learners=['logistic_main', 'spline', 'spline_int2', 'spline_int3', MLP])

SCALES = {
    'paper': {'reps': 1000, 'boot': 1000, 'n': 2500},    # the paper's design; make paper-replication-boot
    'r1000_b0': {'reps': 1000, 'boot': 0, 'n': 2500},    # the default; make paper-replication
    'r100_b100': {'reps': 100, 'boot': 100, 'n': 2500},  # make paper-replication-boot-small
    'r500_b0': {'reps': 500, 'boot': 0, 'n': 2500},      # make families: fewer datasets
    'smoke': {'reps': 4, 'boot': 10, 'n': 2500},         # make smoke
}

DEFAULT_SCALE = 'r1000_b0'  # used when neither --scale nor --reps/--boot is given

# Result folders are grouped by study: a study goes in results/<group>/ for the
# first group its name starts with (other studies go straight in results/).
STUDY_GROUPS = ('paper_replication', 'families', 'many_covariates')

DEFAULT_N = 2500        # run names add the sample size when it differs
MIN_BOOT_SUCCESS = .95  # share of resamples that must succeed for an interval
TARGET_EXPOSURE = 1          # E(Y^{a=1}), as in the paper
BASE_SEED = 20231201

# ---- methods' settings
# MI: imputations per dataset (the authors' R code, MI_tmle/MICE1.R, uses
# impnum = 50) and chained-equation sweeps per imputation (mice's maxit default).
MI_IMPUTATIONS = 50
MI_ITERATIONS = 5
# CV-TMLE-A/B: number of cross-fitting folds.
CV_FOLDS = 5
# ML probability models (every learner but 'spec' and 'logistic_main'): predicted
# probabilities are bounded to [PROBABILITY_BOUND, 1 - PROBABILITY_BOUND].
PROBABILITY_BOUND = 1e-3
# The spline learners' defaults (nuisance/learners.py); a study's
# learner_params overrides them per study.
LEARNER_DEFAULTS = {
    'spline': {'n_knots': 5, 'degree': 3, 'C': 1.0},
    'spline_int2': {'n_knots': 5, 'degree': 3, 'C': 1.0, 'interactions': 2},
    'spline_int3': {'n_knots': 5, 'degree': 3, 'C': 1.0, 'interactions': 3},
}
# L2 penalty on the outcome GLM in the ten-covariate studies (dgp/many_covariates.py):
# at n = 100 the unpenalized fit separates and predicts exactly 0 or 1.
MANY_COVARIATES_OUTCOME_RIDGE = 1.
